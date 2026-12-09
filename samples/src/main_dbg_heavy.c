/* Entry that pulls only dbg_heavy.o out of libdbg_thin.a. */
int dbg_heavy(void);

int main(void)
{
    return dbg_heavy();
}
