#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <string>
#include <vector>
#include <fstream>
#include <dirent.h>
#include <cuda_runtime.h>

#define CK(x) do{cudaError_t e=(x); if(e!=cudaSuccess){printf("CUDA error %s line %d\n",cudaGetErrorString(e),__LINE__);exit(1);}}while(0)

__device__ __forceinline__ int pix(const unsigned char* in, int x, int y, int w, int h){
    x = min(max(x,0),w-1); y = min(max(y,0),h-1);
    return in[y*w+x];
}

// 5x5 Gaussian blur (kernel weights sum to 256)
__global__ void gaussKernel(const unsigned char* in, unsigned char* out, int w, int h){
    int x = blockIdx.x*blockDim.x + threadIdx.x;
    int y = blockIdx.y*blockDim.y + threadIdx.y;
    if(x>=w || y>=h) return;
    const int k[5] = {1,4,6,4,1};
    int sum = 0;
    for(int j=-2;j<=2;j++)
        for(int i=-2;i<=2;i++)
            sum += k[i+2]*k[j+2]*pix(in,x+i,y+j,w,h);
    out[y*w+x] = (unsigned char)(sum/256);
}

// Sobel edge magnitude
__global__ void sobelKernel(const unsigned char* in, unsigned char* out, int w, int h){
    int x = blockIdx.x*blockDim.x + threadIdx.x;
    int y = blockIdx.y*blockDim.y + threadIdx.y;
    if(x>=w || y>=h) return;
    int gx = -pix(in,x-1,y-1,w,h) + pix(in,x+1,y-1,w,h)
             -2*pix(in,x-1,y,w,h) + 2*pix(in,x+1,y,w,h)
             -pix(in,x-1,y+1,w,h) + pix(in,x+1,y+1,w,h);
    int gy = -pix(in,x-1,y-1,w,h) - 2*pix(in,x,y-1,w,h) - pix(in,x+1,y-1,w,h)
             +pix(in,x-1,y+1,w,h) + 2*pix(in,x,y+1,w,h) + pix(in,x+1,y+1,w,h);
    float mag = sqrtf((float)(gx*gx + gy*gy));
    out[y*w+x] = (unsigned char)fminf(mag, 255.0f);
}

bool readPGM(const std::string& p, std::vector<unsigned char>& d, int& w, int& h){
    std::ifstream f(p, std::ios::binary); if(!f) return false;
    std::string m; int mx; f>>m>>w>>h>>mx; f.get();
    if(m!="P5") return false;
    d.resize((size_t)w*h); f.read((char*)d.data(), (size_t)w*h); return true;
}
void writePGM(const std::string& p, const unsigned char* d, int w, int h){
    std::ofstream f(p, std::ios::binary); f<<"P5\n"<<w<<" "<<h<<"\n255\n"; f.write((const char*)d,(size_t)w*h);
}

int main(int argc, char** argv){
    std::string in = argc>1?argv[1]:"data/input", out = argc>2?argv[2]:"data/output";
    std::vector<std::string> files;
    DIR* dir = opendir(in.c_str());
    if(!dir){ printf("Cannot open %s\n", in.c_str()); return 1; }
    dirent* e;
    while((e=readdir(dir))) { std::string n=e->d_name; if(n.size()>4 && n.substr(n.size()-4)==".pgm") files.push_back(n); }
    closedir(dir);
    printf("Found %zu images\n", files.size());

    cudaDeviceProp prop; CK(cudaGetDeviceProperties(&prop,0));
    printf("GPU: %s\n", prop.name);

    cudaEvent_t s,t; cudaEventCreate(&s); cudaEventCreate(&t);
    float total=0;
    for(auto& n: files){
        std::vector<unsigned char> h; int w,ht;
        if(!readPGM(in+"/"+n,h,w,ht)) {printf("skip %s\n",n.c_str()); continue;}
        size_t bytes=(size_t)w*ht;
        unsigned char *dIn,*dBlur,*dEdge;
        CK(cudaMalloc(&dIn,bytes)); CK(cudaMalloc(&dBlur,bytes)); CK(cudaMalloc(&dEdge,bytes));
        CK(cudaMemcpy(dIn,h.data(),bytes,cudaMemcpyHostToDevice));

        dim3 block(16,16), grid((w+15)/16,(ht+15)/16);
        cudaEventRecord(s);
        gaussKernel<<<grid,block>>>(dIn,dBlur,w,ht);
        sobelKernel<<<grid,block>>>(dBlur,dEdge,w,ht);
        CK(cudaGetLastError());
        cudaEventRecord(t); cudaEventSynchronize(t);
        float ms; cudaEventElapsedTime(&ms,s,t); total+=ms;

        std::vector<unsigned char> ob(bytes), oe(bytes);
        CK(cudaMemcpy(ob.data(),dBlur,bytes,cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(oe.data(),dEdge,bytes,cudaMemcpyDeviceToHost));
        writePGM(out+"/blur_"+n,ob.data(),w,ht);
        writePGM(out+"/edge_"+n,oe.data(),w,ht);
        printf("%s %dx%d GPU time %.3f ms\n",n.c_str(),w,ht,ms);
        cudaFree(dIn); cudaFree(dBlur); cudaFree(dEdge);
    }
    printf("TOTAL GPU time: %.3f ms for %zu images\n",total,files.size());
    return 0;
}
