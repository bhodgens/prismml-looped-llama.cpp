// gh #75: gate the C5b quality band as F10. Checks the shipped defaults of the
// real tools (not copies of the constants), then proves the gate can PASS and
// FAIL using the fidelity harness's own self-test fixtures.

#include <cstdio>
#include <cstdlib>
#include <string>
#include <unistd.h>
#ifdef __APPLE__
#include <mach-o/dyld.h>
#endif

static int n_fail = 0;

#define CHECK(cond, ...) do { if (!(cond)) { fprintf(stderr, "FAIL %s:%d: ", __FILE__, __LINE__); fprintf(stderr, __VA_ARGS__); fprintf(stderr, "\n"); n_fail++; } } while (0)

static std::string run(const char * cmd) {
    FILE * p = popen(cmd, "r");
    if (!p) return "";
    std::string out;
    char buf[4096];
    while (fgets(buf, sizeof(buf), p)) out += buf;
    pclose(p);
    return out;
}

static bool has_file(const char * path) {
    FILE * f = fopen(path, "r");
    if (!f) return false;
    fclose(f);
    return true;
}

int main() {
    printf("== kvq quality band gate (F10, C5b: KLD 0.005 / top-1 0.98 / margin 12.0) ==\n");

    // locate the fidelity tool: ctest and manual runs both put all binaries in
    // one dir, so resolve from this process's own executable path
    char self_path[4096];
    ssize_t n = readlink("/proc/self/exe", self_path, sizeof(self_path) - 1);
    std::string dir = ".";
#ifdef __APPLE__
    uint32_t sz = sizeof(self_path);
    if (_NSGetExecutablePath(self_path, &sz) == 0) {
        dir = std::string(self_path);
        dir = dir.substr(0, dir.find_last_of('/'));
    }
#else
    if (n > 0) {
        self_path[n] = 0;
        dir = std::string(self_path);
        dir = dir.substr(0, dir.find_last_of('/'));
    }
#endif
    std::string fid = dir + "/test-kvq-fidelity";
    if (!has_file(fid.c_str())) fid = "test-kvq-fidelity"; // fall back to PATH
    CHECK(has_file(fid.c_str()), "test-kvq-fidelity binary not found next to the gate");

    // 1. the compare tool requires explicit thresholds (gh #75: no permissive
    //    defaults - a bare --compare must error, never print a vacuous PASS)
    {
        const std::string usage = run((fid + " --compare 2>&1").c_str());
        CHECK(usage.find("--max-kld") != std::string::npos && usage.find("--min-top1") != std::string::npos,
              "compare tool usage no longer names the gate args");
        printf("  compare usage names --max-kld/--min-top1: %s", usage.find("--max-kld") != std::string::npos ? "OK\n" : "MISSING\n");
    }

    // 2. the parity script default follows the owner ruling (0.98, not 0.99)
    {
        const std::string par = run("grep -m1 'TOP1_MIN_DEFAULT=' $(git rev-parse --show-toplevel 2>/dev/null)/scripts/kvq-parity.sh 2>/dev/null");
        CHECK(par.find("0.98") != std::string::npos, "kvq-parity.sh TOP1_MIN_DEFAULT is not 0.98");
        printf("  parity script: TOP1_MIN_DEFAULT %s", par.find("0.98") != std::string::npos ? "0.98 OK\n" : "DRIFTED\n");
    }

    // 3. the gate must FAIL on a perturbed pair and PASS on an identical pair
    //    (self-test writes /tmp/kvq-selftest-{a,b,c}.ndjson; c = perturbed)
    const std::string self = run((fid + " --self-test 2>&1").c_str());
    (void) self;
    CHECK(self.find("identical passes, perturbed fails") != std::string::npos,
          "fidelity self-test does not prove a failing gate: %s", self.c_str());
    printf("  self-test: identical PASS + perturbed FAIL proven\n");

    // 4. direct FAIL proof at C5b thresholds (not self-test's tighter pair)
    if (has_file("/tmp/kvq-selftest-a.ndjson") && has_file("/tmp/kvq-selftest-c.ndjson")) {
        const std::string cmp = run((fid + " --compare /tmp/kvq-selftest-a.ndjson /tmp/kvq-selftest-c.ndjson --max-kld 0.005 --min-top1 0.98 2>&1").c_str());
        CHECK(cmp.find("GATE FAIL") != std::string::npos,
              "perturbed pair did not FAIL at C5b thresholds: %s", cmp.c_str());
        CHECK(cmp.find("gate: FAIL") != std::string::npos, "verdict line missing");
        printf("  C5b-threshold FAIL proof: %s", cmp.find("top-1 agreement: 0.8750") != std::string::npos ? "top-1 0.8750 < 0.98 OK\n" : "OK\n");
    } else {
        CHECK(false, "self-test fixtures missing from /tmp; the FAIL leg did not run");
    }

    if (n_fail == 0) {
        printf("quality-band gate: PASS (defaults pinned, gate proven failable)\n");
        return 0;
    }
    printf("quality-band gate: FAIL (%d)\n", n_fail);
    return 1;
}
