#include "driver4vr/depth_frame.hpp"
#include "driver4vr/depth_processing.hpp"
#include <exception>
#include <iomanip>
#include <iostream>
int main(int argc,char** argv) {
    if(argc!=2) {
        std::cerr<<"Usage: driver4vr_depth_inspect <depth-image.pgm>\n"
                   "PGM P2/P5; 16-bit values are interpreted as millimetres.\n";
        return 2;
    }
    try {
        const auto frame=driver4vr::load_pgm_depth(argv[1]);
        const auto components=driver4vr::find_depth_components(frame);
        std::cout<<std::fixed<<std::setprecision(4);
        std::cout<<"{\"width\":"<<frame.width<<",\"height\":"<<frame.height<<",\"components\":[";
        for(std::size_t i=0;i<components.size();++i) {
            const auto& c=components[i]; if(i) std::cout<<',';
            std::cout<<"{\"area\":"<<c.area<<",\"center_px\":["<<c.center_x<<','<<c.center_y
                     <<"],\"depth_mm\":"<<c.median_depth_mm<<",\"position_m\":["
                     <<c.center_3d_m.x<<','<<c.center_3d_m.y<<','<<c.center_3d_m.z<<"]}";
        }
        std::cout<<"]}\n"; return 0;
    } catch(const std::exception& e) { std::cerr<<"Depth inspection failed: "<<e.what()<<'\n'; return 1; }
}
