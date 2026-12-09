/* Member that is NOT selected by the debug-metadata scenario; the sample
 * builder attaches a multi-megabyte .debug_big section to its object so the
 * verifier can prove the service never reads that payload. */
int dbg_heavy(void)
{
    return 42;
}
