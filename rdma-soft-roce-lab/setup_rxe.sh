#!/bin/sh
# Soft-RoCE setup on Ubuntu/Debian. Run as root on each VM (or once, for a single-VM loopback lab).
set -e
apt-get install -y rdma-core ibverbs-utils perftest libibverbs-dev build-essential
modprobe rdma_rxe
NETDEV=${1:-$(ip -o route get 1.1.1.1 | sed -n 's/.* dev \([^ ]*\).*/\1/p')}
rdma link add rxe0 type rxe netdev "$NETDEV"
rdma link show
ibv_devinfo -d rxe0 | grep -E 'state|active_mtu|link_layer'
