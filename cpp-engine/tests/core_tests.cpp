#include "driver4vr/depth_frame.hpp"
#include "driver4vr/depth_processing.hpp"
#include <algorithm>
#include <cmath>
#include <cassert>
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <vector>
int main() {
    using namespace driver4vr;
    DepthFrame frame{32,24,std::vector<std::uint16_t>(32*24,0)};
    for(std::size_t y=3;y<9;++y) for(std::size_t x=4;x<10;++x) frame.depth_mm[y*32+x]=1500;
    for(std::size_t y=14;y<20;++y) for(std::size_t x=22;x<28;++x) frame.depth_mm[y*32+x]=1800;
    const auto blobs=find_depth_components(frame,CameraIntrinsics{100,100,16,12});
    assert(blobs.size()==2);
    assert(blobs[0].area==36 && blobs[1].area==36);
    std::vector<float> depths{blobs[0].median_depth_mm,blobs[1].median_depth_mm};
    std::sort(depths.begin(),depths.end());
    assert(depths[0]==1500.0F && depths[1]==1800.0F);
    assert(std::abs(blobs[0].center_3d_m.z-blobs[0].median_depth_mm/1000.0F)<1e-6F);
    SegmentationConfig small;
    small.min_area=1;
    small.max_area=1;
    assert(find_depth_components(frame,CameraIntrinsics{},small).empty());
    bool rejected=false;
    try { DepthFrame bad{2,2,{1,2,3}}; (void)find_depth_components(bad); }
    catch(const std::invalid_argument&) { rejected=true; }
    assert(rejected);
    std::cout<<"core tests passed\n";
}
