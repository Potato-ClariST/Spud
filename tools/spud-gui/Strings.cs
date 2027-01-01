namespace SpudGui
{
    // A desktop process owns a single shell. Readers include background transfers.
    internal static class L
    {
        internal static volatile bool English = true;
        internal static string T(string zh, string en) { return English ? en : zh; }
    }
}
