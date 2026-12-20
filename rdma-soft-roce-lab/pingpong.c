// pingpong.c - minimal RC verbs ping-pong over Soft-RoCE (or any RDMA NIC).
//   server:  ./pingpong -d rxe0 -m send -s 4096 -n 10000
//   client:  ./pingpong -d rxe0 -m send -s 4096 -n 10000 <server-ip>
// Both sides must use the same -s and -n; the program checks this after the TCP exchange.
// -m send  : SEND/RECV both ways (two-sided)
// -m write : RDMA WRITE_WITH_IMM both ways (one-sided data, imm wakes the peer)
// Control info (QP number, GID, rkey, addr) is exchanged over a TCP socket.
#define _GNU_SOURCE
#include <infiniband/verbs.h>
#include <arpa/inet.h>
#include <netdb.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

#define PORT "18515"
static int GID_IDX = 1; /* -g; pick the RoCE v2 IPv4 entry shown by `show_gids` */

struct conn { uint32_t qpn, psn, rkey, size, iters; uint64_t addr; union ibv_gid gid; };

#define DIE(...) do { fprintf(stderr, __VA_ARGS__); fputc('\n', stderr); exit(1); } while (0)

static int tcp_setup(const char *host) {
    struct addrinfo hints = {.ai_family = AF_INET, .ai_socktype = SOCK_STREAM, .ai_flags = host ? 0 : AI_PASSIVE}, *res;
    if (getaddrinfo(host, PORT, &hints, &res)) DIE("getaddrinfo");
    int fd = socket(res->ai_family, SOCK_STREAM, 0);
    if (host) { if (connect(fd, res->ai_addr, res->ai_addrlen)) DIE("connect"); }
    else {
        int one = 1; setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof one);
        if (bind(fd, res->ai_addr, res->ai_addrlen) || listen(fd, 1)) DIE("bind/listen");
        fd = accept(fd, NULL, NULL);
    }
    freeaddrinfo(res);
    return fd;
}

static void exchange(int fd, struct conn *mine, struct conn *theirs) {
    if (write(fd, mine, sizeof *mine) != sizeof *mine) DIE("tcp write");
    if (read(fd, theirs, sizeof *theirs) != sizeof *theirs) DIE("tcp read");
}

static void barrier(int fd) { char c = 'x'; if (write(fd, &c, 1) != 1 || read(fd, &c, 1) != 1) DIE("barrier"); }

static double now_us(void) {
    struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec * 1e6 + t.tv_nsec / 1e3;
}

static void wait_cqe(struct ibv_cq *cq, struct ibv_wc *wc) {
    int n;
    while ((n = ibv_poll_cq(cq, 1, wc)) == 0) ; /* busy poll: no syscalls, lowest latency */
    if (n < 0 || wc->status != IBV_WC_SUCCESS)
        DIE("CQE error: %s (opcode %d)", ibv_wc_status_str(wc->status), wc->opcode);
}

int main(int argc, char **argv) {
    const char *dev = "rxe0", *mode = "send", *host = NULL;
    size_t size = 64; int iters = 1000, opt;
    while ((opt = getopt(argc, argv, "d:m:s:n:g:")) != -1) {
        if (opt == 'd') dev = optarg; else if (opt == 'm') mode = optarg;
        else if (opt == 'g') GID_IDX = atoi(optarg); else if (opt == 's') size = atol(optarg); else if (opt == 'n') iters = atoi(optarg);
        else DIE("usage: %s [-d dev] [-m send|write] [-s bytes] [-n iters] [-g gid_idx] [server-ip]", argv[0]);
    }
    if (optind < argc) host = argv[optind];
    int use_write = !strcmp(mode, "write");

    /* 1. device context, protection domain */
    int nd; struct ibv_device **list = ibv_get_device_list(&nd), *d = NULL;
    for (int i = 0; i < nd; i++) if (!strcmp(ibv_get_device_name(list[i]), dev)) d = list[i];
    if (!d) DIE("device %s not found", dev);
    struct ibv_context *ctx = ibv_open_device(d);
    struct ibv_pd *pd = ibv_alloc_pd(ctx);

    /* 2. memory registration: pin the buffer, get lkey/rkey */
    char *buf = aligned_alloc(4096, size * 2 > 4096 ? size * 2 : 4096);
    memset(buf, host ? 'C' : 'S', size * 2);
    char *sbuf = buf, *rbuf = buf + size;           /* send half / receive half */
    struct ibv_mr *mr = ibv_reg_mr(pd, buf, size * 2,
        IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_WRITE);
    if (!mr) DIE("ibv_reg_mr");

    /* 3. completion queue + RC queue pair */
    struct ibv_cq *cq = ibv_create_cq(ctx, 16, NULL, NULL, 0);
    struct ibv_qp_init_attr qia = {.send_cq = cq, .recv_cq = cq, .qp_type = IBV_QPT_RC,
        .cap = {.max_send_wr = 4, .max_recv_wr = 4, .max_send_sge = 1, .max_recv_sge = 1}};
    struct ibv_qp *qp = ibv_create_qp(pd, &qia);
    if (!qp) DIE("ibv_create_qp");

    /* 4. INIT */
    struct ibv_qp_attr a = {.qp_state = IBV_QPS_INIT, .pkey_index = 0, .port_num = 1,
        .qp_access_flags = IBV_ACCESS_REMOTE_WRITE};
    if (ibv_modify_qp(qp, &a, IBV_QP_STATE | IBV_QP_PKEY_INDEX | IBV_QP_PORT | IBV_QP_ACCESS_FLAGS))
        DIE("modify INIT");

    /* post the first receive BEFORE going RTR, so the peer's first message never finds an empty RQ */
    struct ibv_sge rsge = {.addr = (uintptr_t)rbuf, .length = size, .lkey = mr->lkey};
    struct ibv_recv_wr rwr = {.wr_id = 1, .sg_list = &rsge, .num_sge = 1}, *bad_r;
    if (ibv_post_recv(qp, &rwr, &bad_r)) DIE("post_recv");

    /* 5. out-of-band exchange of addressing info */
    struct conn mine = {.qpn = qp->qp_num, .psn = 0, .rkey = mr->rkey, .size = size, .iters = iters, .addr = (uintptr_t)rbuf}, theirs;
    if (ibv_query_gid(ctx, 1, GID_IDX, &mine.gid)) DIE("query_gid");
    int fd = tcp_setup(host);
    exchange(fd, &mine, &theirs);
    if (theirs.size != mine.size || theirs.iters != mine.iters)
        DIE("-s/-n mismatch: local size=%u iters=%u, remote size=%u iters=%u (both sides must match)",
            mine.size, mine.iters, theirs.size, theirs.iters);

    /* 6. RTR then RTS */
    struct ibv_qp_attr rtr = {.qp_state = IBV_QPS_RTR, .path_mtu = IBV_MTU_1024,
        .dest_qp_num = theirs.qpn, .rq_psn = theirs.psn, .max_dest_rd_atomic = 1, .min_rnr_timer = 12,
        .ah_attr = {.is_global = 1, .port_num = 1,
            .grh = {.dgid = theirs.gid, .sgid_index = GID_IDX, .hop_limit = 1}}};
    if (ibv_modify_qp(qp, &rtr, IBV_QP_STATE | IBV_QP_AV | IBV_QP_PATH_MTU | IBV_QP_DEST_QPN |
        IBV_QP_RQ_PSN | IBV_QP_MAX_DEST_RD_ATOMIC | IBV_QP_MIN_RNR_TIMER)) DIE("modify RTR");
    struct ibv_qp_attr rts = {.qp_state = IBV_QPS_RTS, .timeout = 14, .retry_cnt = 7, .rnr_retry = 5,
        .sq_psn = mine.psn, .max_rd_atomic = 1};
    if (ibv_modify_qp(qp, &rts, IBV_QP_STATE | IBV_QP_TIMEOUT | IBV_QP_RETRY_CNT |
        IBV_QP_RNR_RETRY | IBV_QP_SQ_PSN | IBV_QP_MAX_QP_RD_ATOMIC)) DIE("modify RTS");
    barrier(fd);   /* both sides are RTS and have a recv posted */

    /* 7. ping-pong. Client sends first, then waits; server waits, then replies. */
    struct ibv_sge ssge = {.addr = (uintptr_t)sbuf, .length = size, .lkey = mr->lkey};
    struct ibv_send_wr swr = {.wr_id = 2, .sg_list = &ssge, .num_sge = 1, .send_flags = IBV_SEND_SIGNALED}, *bad_s;
    if (use_write) { swr.opcode = IBV_WR_RDMA_WRITE_WITH_IMM; swr.imm_data = htonl(42);
        swr.wr.rdma.remote_addr = theirs.addr; swr.wr.rdma.rkey = theirs.rkey; }
    else swr.opcode = IBV_WR_SEND;

    struct ibv_wc wc; double t0 = now_us();
    for (int i = 0; i < iters; i++) {
        if (host) { if (ibv_post_send(qp, &swr, &bad_s)) DIE("post_send"); wait_cqe(cq, &wc); }
        wait_cqe(cq, &wc);                                      /* peer's message arrived */
        if (ibv_post_recv(qp, &rwr, &bad_r)) DIE("post_recv"); /* replenish before replying */
        if (!host) { if (ibv_post_send(qp, &swr, &bad_s)) DIE("post_send"); wait_cqe(cq, &wc); }
    }
    double dt = now_us() - t0;
    if (host) printf("%s size=%zu iters=%d  avg RTT=%.2f us  one-way~%.2f us  %.2f MB/s (both dirs)\n",
        mode, size, iters, dt / iters, dt / iters / 2, 2.0 * size * iters / dt);
    barrier(fd);                     /* don't tear down while peer is mid-flight */
    ibv_destroy_qp(qp); ibv_destroy_cq(cq); ibv_dereg_mr(mr); ibv_dealloc_pd(pd); ibv_close_device(ctx);
    return 0;
}
