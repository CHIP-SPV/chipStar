#include <cooperative_groups.h>

__global__ void k(int *p) {
  cooperative_groups::thread_block b = cooperative_groups::this_thread_block();
  b.sync();
  p[b.thread_rank()] = b.size();
}

int main() { return 0; }
