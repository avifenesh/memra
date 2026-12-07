#include <cuda.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <unistd.h>
#include <string>

static void checked(CUresult result) {
    if (result == CUDA_SUCCESS) return;
    const char* msg = nullptr; cuGetErrorString(result, &msg);
    std::fprintf(stderr, "CUDA probe error %s\n", msg ? msg : "unknown"); std::exit(1);
}
int main() {
    const std::string gate = std::getenv("MEMRA_CUPTI_DEFER");
    checked(cuInit(0)); CUdevice dev; checked(cuDeviceGet(&dev,0));
    CUcontext ctx; checked(cuDevicePrimaryCtxRetain(&ctx,dev)); checked(cuCtxSetCurrent(ctx));
    CUdeviceptr device; void* host; checked(cuMemAlloc(&device,32768)); checked(cuMemAllocHost(&host,32768));
    std::memset(host,5,32768); checked(cuMemcpyHtoD(device,host,8192)); checked(cuCtxSynchronize());
    if (access((gate+".loaded").c_str(),F_OK) || !access(std::getenv("MEMRA_CUPTI_TRACE"),F_OK)) return 2;
    int fd = open(gate.c_str(),O_WRONLY); if (fd<0 || write(fd,"T",1)!=1) return 3; close(fd);
    for (int i=0; i<200 && access((gate+".active").c_str(),F_OK); ++i) usleep(50000);
    if (access((gate+".active").c_str(),F_OK)) return 4;
    unsigned marker=1; fd=open(std::getenv("MEMRA_CUPTI_WINDOW"),O_WRONLY);
    if (fd<0 || pwrite(fd,&marker,sizeof(marker),0)!=sizeof(marker)) return 5;
    checked(cuMemcpyHtoD(device,host,16384));checked(cuCtxSynchronize());marker=0;
    if (pwrite(fd,&marker,sizeof(marker),0)!=sizeof(marker)) return 6; close(fd);
    checked(cuMemFreeHost(host));checked(cuMemFree(device));checked(cuDevicePrimaryCtxRelease(dev));
    return 0;
}
