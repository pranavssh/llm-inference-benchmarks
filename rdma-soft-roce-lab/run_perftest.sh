#!/bin/sh
# Run one perftest as server or client, saving client output.
# usage: ./run_perftest.sh server <test> <gid_idx>
#        ./run_perftest.sh client <test> <gid_idx> <server_ip>
# test: ib_write_bw ib_write_lat ib_read_lat ib_send_lat
ROLE=$1; TEST=$2; GID=$3; IP=$4
mkdir -p results
if [ "$ROLE" = server ]; then
  exec $TEST -d rxe0 -x "$GID" -a
else
  { uname -r; nproc; echo; } > results/$TEST.txt
  $TEST -d rxe0 -x "$GID" -a "$IP" | tee -a results/$TEST.txt
fi
