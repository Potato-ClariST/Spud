# Security and privacy

## Running Spud

On startup, Spud Console and interactive CLI commands check public release metadata at `api.github.com` over HTTPS. The request uses a fixed user agent and sends no model paths, prompts or API keys. To disable checks before the first launch, set `SPUD_NO_UPDATE_CHECK=1` or run `spud updates --channel off`. See [release channels](docs/configuration.md#release-channels).

The browser launcher listens on loopback by default at `http://127.0.0.1:14938`. Direct `spud serve` uses port 8081 by default. A local process can call a key-free endpoint. Keep local-only access on shared or untrusted networks.

The `--trust-tailscale` exception checks the RFC 6598 shared address range `100.64.0.0/10`. Carrier-grade NAT also uses this range. An address alone cannot establish tailnet membership. On shared tailnets, leave this option off and require a bearer key.

LAN and Tailscale are opt-in. A trusted subnet or interface can permit requests without a bearer key. Enable only the addresses you intend to share, restrict incoming traffic with the host firewall and review the [server settings](docs/api.md). Keep keys out of scripts, screenshots and bug reports. Do not expose an unauthenticated inference endpoint to the internet.

Download models from a source you trust. Keep verification enabled. For a portable build, check the exact archive and checksum before running it. A matching hash checks file integrity and does not establish publisher identity.

Local storage includes settings, chats and workspace references. Browser history can include attached images. Deleting the executable or ZIP leaves profile data in place. Review any file supplied to a model or client. Treat generated commands as untrusted until reviewed.

## Reporting a problem

For suspected vulnerabilities, use GitHub private vulnerability reporting if enabled, or contact the maintainer privately. If neither is available, request a private channel without posting sensitive details. Include the version, operating system and a minimal synthetic reproduction. Omit private prompts, weights, access tokens, IP addresses, account names, crash dumps and raw worker logs.
