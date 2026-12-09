/* Version 1 of a member used by the "replaced object" end-to-end check.
 * samples/make_samples.sh builds this as obj/dbg/swap_v1.o and swap_v2.c as
 * obj/dbg/swap_v2.o; the verifier swaps the bytes of obj/dbg/swap.o while
 * keeping its path, size and mtime identical. */
int swap_fn(void)
{
    return 10;
}
