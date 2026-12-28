#pragma once
#include <sys/mman.h>
#include <unistd.h>
#include <fcntl.h>
#include <cerrno>
#include <cmath>
#include <cstdlib>
#include <string>
#include <algorithm>
#include <cstring>
#include <memory>
#include <limits>
#include <stdexcept>
#include <vector>
#include "sphere_panorama_crop.hpp"

// Back original JPEGs and the large final raster with reclaimable temporary
// files, rather than keeping every decoded image in the process heap. Files
// are unlinked immediately, including if a stitch is interrupted.
namespace panorama_resolution {
class MappedMat {
    int fd=-1;
    void* address=MAP_FAILED;
    size_t bytes=0;
public:
    cv::Mat mat;
    MappedMat(const std::string& dir,int rows,int cols,int type) {
        bytes=size_t(rows)*cols*CV_ELEM_SIZE(type);
        if(!bytes||bytes>size_t(std::numeric_limits<off_t>::max()))
            throw std::runtime_error("Invalid full-resolution raster size");
        std::string name=dir+"/panorama-raster-XXXXXX";
        std::vector<char> path(name.begin(),name.end());path.push_back(0);
        fd=mkstemp(path.data());
        if(fd<0)throw std::runtime_error("Cannot create panorama temporary raster: "+std::string(strerror(errno)));
        unlink(path.data());
        try {
            // Reserve real disk space before mapping: an exhausted sparse
            // file could otherwise signal SIGBUS while rendering.
            int allocated=posix_fallocate(fd,0,static_cast<off_t>(bytes));
            if(allocated!=0){
                if(allocated!=EOPNOTSUPP&&allocated!=ENOSYS&&allocated!=EINVAL)
                    throw std::runtime_error("Insufficient storage for full-resolution panorama: "+std::string(strerror(allocated)));
                std::vector<unsigned char> zero(1024*1024,0);
                size_t remaining=bytes;
                while(remaining){
                    size_t count=std::min(remaining,zero.size());
                    ssize_t written=write(fd,zero.data(),count);
                    if(written<0&&errno==EINTR)continue;
                    if(written<=0)throw std::runtime_error("Insufficient storage for full-resolution panorama");
                    remaining-=size_t(written);
                }
            }
            address=mmap(nullptr,bytes,PROT_READ|PROT_WRITE,MAP_SHARED,fd,0);
            if(address==MAP_FAILED)throw std::runtime_error("Cannot map full-resolution panorama raster");
            mat=cv::Mat(rows,cols,type,address);
        } catch(...) {if(address!=MAP_FAILED)munmap(address,bytes);close(fd);fd=-1;throw;}
    }
    MappedMat(const MappedMat&)=delete;
    MappedMat& operator=(const MappedMat&)=delete;
    ~MappedMat(){mat.release();if(address!=MAP_FAILED)munmap(address,bytes);if(fd>=0)close(fd);}
    void releasePages(){
        // Write the raster back before making its cached pages reclaimable.
        if(msync(address,bytes,MS_SYNC)!=0)
            throw std::runtime_error("Cannot store full-resolution panorama raster");
        madvise(address,bytes,MADV_DONTNEED);
    }
};
struct Input {
    std::string scratchDir;
    std::vector<std::string> jpegPaths; // same order as solved cameras
    std::vector<double> focal;          // pixels in registration images
    std::vector<double> longitude;      // solved camera centre, radians
    std::vector<double> latitude;       // positive down, radians
    bool imported=false;                // arbitrary covered aspect; retain every centre
};
inline int chartWidth(const std::vector<double>& nativeFocal){
    if(nativeFocal.empty())throw std::runtime_error("Missing panorama camera scale");
    auto f=nativeFocal;std::sort(f.begin(),f.end());
    double v=f.size()%2?f[f.size()/2]:(f[f.size()/2-1]+f[f.size()/2])*.5;
    double w=2*std::ceil(CV_PI*v);
    if(!std::isfinite(w)||w<2||w>200000)
        throw std::runtime_error("Invalid full-resolution panorama focal scale");
    return static_cast<int>(w);
}
inline int row(double latitude,int height){
    return std::clamp(int(std::floor((latitude+CV_PI/2)*height/CV_PI)),0,height-1);
}
inline int column(double longitude,int width){
    return std::clamp(int(std::floor((longitude+CV_PI)*width/(2*CV_PI))),0,width-1);
}
}
