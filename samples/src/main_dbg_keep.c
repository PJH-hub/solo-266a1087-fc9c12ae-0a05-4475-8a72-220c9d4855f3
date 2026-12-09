/* Entry that pulls only dbg_keep.o out of libdbg_thin.a. */
int dbg_keep(void);

int main(void)
{
    return dbg_keep();
}
