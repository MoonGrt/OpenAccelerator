#include <stdio.h>

int main(int argc, char **argv) {
  (void)argc;
  (void)argv;
  return ferror(stdout) ? 1 : 0;
}
