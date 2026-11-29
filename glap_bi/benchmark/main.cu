#include "glap_bi/ldbc_bi/workload.h"
#include "glap_bi/service/serve.h"

#include <iostream>
#include <string>

int main(int argc, char **argv)
{
    if (argc >= 2 && std::string(argv[1]) == "serve")
    {
        return GLAP::Service::runServeMode(
            argc,
            argv,
            GLAP::LdbcBi::loadGraph,
            GLAP::LdbcBi::processQuery,
            GLAP::LdbcBi::warmupQuery);
    }

    std::cerr << "Usage: " << argv[0] << " serve [--sf <scale_factor>] [--output-dir <dir>]" << std::endl;
    return -1;
}
