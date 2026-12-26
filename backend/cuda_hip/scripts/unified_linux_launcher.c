/* Unified Linux launcher for STAR_gpu: dispatches transparently to the CUDA or HIP engine.
 *
 * Selection order:
 *   1. STAR_GPU_BACKEND env var ("cuda" or "hip") if explicitly set by user;
 *   2. NVIDIA device node (/dev/nvidiactl or /dev/nvidia0) -> CUDA engine;
 *   3. AMD KFD device node (/dev/kfd) -> HIP engine;
 *   4. Fallback when no GPU node is visible -> CUDA engine (runs exact CPU fallback automatically).
 */
#include <limits.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

static int exists(const char *p) { return access(p, F_OK) == 0; }

int main(int argc, char **argv) {
    char self[PATH_MAX];
    ssize_t n = readlink("/proc/self/exe", self, sizeof(self) - 1);
    if (n <= 0 || n >= (ssize_t)sizeof(self) - 1) {
        fprintf(stderr, "STAR_gpu launcher: cannot resolve own path via /proc/self/exe\n");
        return 127;
    }
    self[n] = '\0';
    char *slash = strrchr(self, '/');
    if (slash) *slash = '\0';  /* self now = <pkg>/bin */

    const char *choice = getenv("STAR_GPU_BACKEND");
    const char *sub = NULL;
    if (choice && strcmp(choice, "hip") == 0) {
        sub = "hip";
    } else if (choice && strcmp(choice, "cuda") == 0) {
        sub = "cuda";
    } else {
        if (exists("/dev/nvidiactl") || exists("/dev/nvidia0")) {
            sub = "cuda";
        } else if (exists("/dev/kfd")) {
            sub = "hip";
        } else {
            sub = "cuda";
        }
    }

    char target[PATH_MAX];
    int m = snprintf(target, sizeof(target), "%s/../%s/bin/STAR_gpu", self, sub);
    if (m < 0 || m >= (int)sizeof(target)) {
        fprintf(stderr, "STAR_gpu launcher: engine path too long\n");
        return 127;
    }
    execv(target, argv);
    fprintf(stderr, "STAR_gpu launcher: failed to exec %s\n", target);
    return 127;
}
