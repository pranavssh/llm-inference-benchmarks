# RDMA Soft-RoCE lab

Scripts for learning RDMA verbs on a Linux VM with Soft-RoCE (`rdma_rxe`), no RDMA hardware needed.
Soft-RoCE is CPU-bound: the numbers show curve shapes, not real RDMA performance.

Needs a kernel that ships `rdma_rxe` (Debian: `linux-image-amd64`, not the `-cloud` flavor; Ubuntu: `linux-modules-extra`).

1. `sudo ./setup_rxe.sh` : installs packages, loads `rdma_rxe`, creates `rxe0`.
2. `./gids.sh` : note the index of the RoCE v2 row with your IPv4 address (`<g>`).
3. `gcc -O2 -Wall -o pingpong pingpong.c -libverbs`
4. Server: `./pingpong -d rxe0 -g <g> -m send -s 4096 -n 10000` ; client: `./pingpong -d rxe0 -g <g> -m send -s 4096 -n 10000 <server-ip>`. Both sides need the same `-s` and `-n`. Repeat with `-m write`.
5. perftest sweeps: `./run_perftest.sh server ib_write_lat <g>` then `./run_perftest.sh client ib_write_lat <g> <server-ip>`.
