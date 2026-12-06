// Eight corners in precisely the Python reference order. No fused operations.
#include <cstdint>
#include <cstring>
extern "C" void interpolate_exact(const void* field, int kind,
    const int64_t* keys, const float* weights, int64_t n, float* out) {
  for (int64_t i=0;i<n;++i) {
    float* dst=out+i*1024;
    for(int c=0;c<1024;++c) dst[c]=0.0f;
    for(int j=0;j<8;++j) {
      const int64_t offset=keys[i*8+j]*1024;
      const float w=weights[i*8+j];
      if(kind==0) {
        const float* src=static_cast<const float*>(field)+offset;
        for(int c=0;c<1024;++c) dst[c]=dst[c]+src[c]*w;
      } else {
        const uint16_t* src=static_cast<const uint16_t*>(field)+offset;
        for(int c=0;c<1024;++c) {
          uint32_t bits=uint32_t(src[c])<<16;float value;
          std::memcpy(&value,&bits,sizeof(value));
          dst[c]=dst[c]+value*w;
        }
      }
    }
  }
}
