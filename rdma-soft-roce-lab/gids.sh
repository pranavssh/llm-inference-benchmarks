#!/bin/sh
# List the GIDs of an RDMA device (rxe0 by default). Use the index of the RoCE v2 row as -g / -x.
DEV=${1:-rxe0}
for i in $(seq 0 15); do
  g=$(cat /sys/class/infiniband/$DEV/ports/1/gids/$i 2>/dev/null) || continue
  t=$(cat /sys/class/infiniband/$DEV/ports/1/gid_attrs/types/$i 2>/dev/null)
  echo "$i  $g  $t"
done
