"""Author a per-user Windows MSI from a verified Build-SpudPortable staging directory."""
import argparse
import hashlib
import json
from pathlib import Path
import uuid

try:
    import msilib as msi
    from msilib import add_data, schema, sequence
except ImportError:
    raise SystemExit("MSI packaging requires 64-bit CPython 3.12 for Windows with msilib.")

UPGRADE = "{8A6419B3-344A-479D-9858-58BE3AF4C07E}"
ICON = Path(__file__).resolve().parents[1] / "tools/spud-gui/Spud.ico"


def actions(db, version):
    # Detect equal-version preview rebuilds as upgrades. Remove the previous
    # files inside the rollback transaction, before copying the new binaries.
    add_data(db, "Upgrade", [
        (UPGRADE, None, version, None, 0x200, None, "SPUD_PREVIOUS"),
        (UPGRADE, version, None, None, 0x002, None, "SPUD_NEWER"),
    ])
    add_data(db, "LaunchCondition", [
        ("Installed OR (VersionNT64 AND NOT ALLUSERS)", "Run Spud Setup for the current user on Windows x64."),
        ("Installed OR NOT SPUD_NEWER", "A newer version of Spud Console is already installed."),
    ])
    for table in ("InstallExecuteSequence", "InstallUISequence", "AdminExecuteSequence", "AdminUISequence"):
        rows = []
        for action, condition, order in getattr(sequence, table):
            if order < 0:  # Skip references to sample dialogs.
                continue
            if action == "LaunchConditions":
                order = 300  # After FindRelatedProducts.
            if action == "RemoveExistingProducts":
                condition, order = "SPUD_PREVIOUS", 1520
            rows.append((action, condition, order))
        add_data(db, table, rows)

    add_data(db, "TextStyle", [("Normal", "Segoe UI", 9, None, 0), ("Header", "Segoe UI", 12, None, 1)])
    add_data(db, "InstallUISequence", [
        ("ConfirmInstall", "NOT Installed", 1250),
        ("Finished", "NOT Installed", -1),
    ])
    confirm = msi.Dialog(db, "ConfirmInstall", 50, 50, 320, 152, 3, "Spud Setup", "Install", "Install", "Cancel")
    confirm.text("Title", 14, 10, 296, 19, 3, "{\\Header}Install Spud Console [ProductVersion]")
    confirm.text("Location", 14, 37, 296, 42, 3, "For this Windows account only. A shortcut will appear in Start.\n[INSTALLDIR]")
    confirm.text("Stop", 14, 83, 296, 24, 3, "Before updating, stop the server from the system tray and close Spud.")
    confirm.line("Line", 0, 111, 320, 1)
    confirm.pushbutton("Install", 175, 121, 62, 20, 3, "&Install", "Cancel").event("EndDialog", "Return")
    confirm.pushbutton("Cancel", 244, 121, 62, 20, 3, "Cancel", "Install").event("EndDialog", "Exit")
    done = msi.Dialog(db, "Finished", 50, 50, 310, 116, 3, "Spud Setup", "Done", "Done", "Done")
    done.text("Title", 14, 10, 280, 19, 3, "{\\Header}Spud Console is installed")
    done.text("Hint", 14, 35, 280, 41, 3, "Open Spud Console from Start. After closing the window, right-click the Spud icon in the system tray to stop the server.")
    done.pushbutton("Done", 234, 84, 62, 20, 3, "&Finish", "Done").event("EndDialog", "Return")


def payload(db, bundle, files):
    add_data(db, "Directory", [
        ("TARGETDIR", None, "SourceDir"),
        ("LocalAppDataFolder", "TARGETDIR", "."),
        ("ProgramMenuFolder", "TARGETDIR", "."),
        ("Programs", "LocalAppDataFolder", "Programs"),
        ("INSTALLDIR", "Programs", "Spud"),
    ])
    add_data(db, "Feature", [("Spud", None, "Spud Console", None, 1, 1, "INSTALLDIR", 0)])
    cabinet = msi.CAB("Spud.cab")
    folders = {Path("."): "INSTALLDIR"}
    for path in files:
        for parent in reversed(path.parents):
            if parent in folders:
                continue
            key = "D%07d" % len(folders)
            folders[parent] = key
            add_data(db, "Directory", [(key, folders[parent.parent], key + "|" + parent.name)])

    # HKCU key paths allow non-advertised Start menu shortcuts and keep all
    # components in the installing user's profile, including on shared PCs.
    for path, folder in folders.items():
        guid = "{" + str(uuid.uuid5(uuid.UUID(UPGRADE), path.as_posix())).upper() + "}"
        marker = "Key_" + folder
        add_data(db, "Component", [(folder, guid, folder, 0x104, None, marker)])
        add_data(db, "FeatureComponents", [("Spud", folder)])
        add_data(db, "Registry", [(marker, 1, r"Software\Spud\Console", path.as_posix(), "[ProductCode]", folder)])
        add_data(db, "RemoveFile", [("Clean_" + folder, folder, None, folder, 2)])

    for i, path in enumerate(files):
        source = bundle / path
        short = "F%07d" % i
        key = "ConsoleExe" if path.name == "Spud-GUI.exe" else short
        order, _ = cabinet.append(str(source), path.name, key)
        add_data(db, "File", [(key, folders[path.parent], short + "|" + path.name,
                               source.stat().st_size, None, None, 512, order)])
    add_data(db, "Icon", [("Spud.exe", msi.Binary(str(ICON)))])
    add_data(db, "Shortcut", [("Launch", "ProgramMenuFolder", "Spud|Spud Console", "INSTALLDIR",
                               "[#ConsoleExe]", None, "Spud Console", None, "Spud.exe", 0, 1, "INSTALLDIR")])
    cabinet.commit(db)


def build(bundle):
    if not msi.AMD64 or not bundle.name.endswith("-Portable"):
        raise SystemExit("Use x64 Python and the staged Spud portable folder.")
    manifest = json.loads((bundle / "manifest.json").read_text(encoding="utf-8"))
    files = [Path("manifest.json")]
    for entry in manifest["files"]:
        path = bundle / entry["path"]
        if not path.resolve().is_relative_to(bundle) or hashlib.sha256(path.read_bytes()).hexdigest() != entry["sha256"]:
            raise ValueError(f"Invalid staged file {path}")
        files.append(path.relative_to(bundle))
    version = manifest["version"]
    dest = bundle.with_name(bundle.name.removesuffix("-Portable") + ".msi")
    db = msi.init_database(str(dest), schema, "Spud Console", msi.gen_uuid(), version, "Spud")
    summary = db.GetSummaryInformation(2)
    summary.SetProperty(msi.PID_WORDCOUNT, 10)  # Compressed, long names, no elevation.
    summary.SetProperty(msi.PID_PAGECOUNT, 500)
    summary.Persist()
    add_data(db, "Property", [
        ("UpgradeCode", UPGRADE), ("ARPPRODUCTICON", "Spud.exe"), ("ARPNOMODIFY", "1"),
        ("SecureCustomProperties", "SPUD_PREVIOUS;SPUD_NEWER"), ("DefaultUIFont", "Normal"),
    ])
    actions(db, version)
    payload(db, bundle, files)
    db.Commit()
    return dest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle", type=Path)
    output = build(parser.parse_args().bundle.resolve(strict=True))
    digest = hashlib.sha256(output.read_bytes()).hexdigest()
    Path(str(output) + ".sha256").write_text(f"{digest}  {output.name}\n", encoding="ascii")
    print(output)
