#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>
#include <utility>
#include <omp.h>
extern "C" int groups(int n, int k, int m, const int* anchor,
                      const int* field, const int* search, const float* patches,
                      int* out, float* cost) {
    int fail=0;
    omp_set_dynamic(0);
    #pragma omp parallel num_threads(3) reduction(+:fail)
    {
        std::vector<std::pair<float,int>> buffer(m);
        #pragma omp for schedule(static)
        for (int ii=0;ii<n;ii++) {
            int a=anchor[ii], ref=field[a], nvalid=0;
            if (ref<0) {++fail;continue;}
            const float* x=patches+int64_t(ref)*189;
            for(int j=0;j<m;j++){
                int b=field[a+search[j]];
                if(b<0||b==ref)continue;
                const float* z=patches+int64_t(b)*189;
                
                float d=0.f;
                #pragma omp simd reduction(+:d)
                for(int c=0;c<189;c++) {
                    float dif=x[c]-z[c];d+=dif*dif;
                }
                buffer[nvalid++]={d,b};
            }
            if (nvalid<k-1) {++fail;continue;}
            std::partial_sort(buffer.begin(),buffer.begin()+k-1,buffer.begin()+nvalid);
            out[ii*k]=ref;
            cost[ii*k]=0;
            for(int j=1;j<k;j++) {
                out[ii*k+j]=buffer[j-1].second;
                cost[ii*k+j]=buffer[j-1].first;
            }
        }
    }
    return fail;
}

extern "C" int aggregate(int n,int k,const int* neighbors,const int* offsets,
                         const int* centers,const double* filtered,
                         const double* weight,const double* taper,double* field){
    for (int i=0;i<n;i++) {
        for (int j=0;j<k;j++) {
            int idx=i*k+j;
            const int c=centers[neighbors[idx]];
            const double* v=filtered+int64_t(idx)*162;
            for (int r=0;r<27;r++) {
                double* acc=field+int64_t(c+offsets[r])*7;
                double w=taper[r]*weight[i];
                for(int f=0;f<6;f++)acc[f]+=w*v[r*6+f];
                acc[6]+=w;
            }
        }
    }
    return 0;
}
