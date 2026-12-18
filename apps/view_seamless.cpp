#include "holonomy/core/viewer.h"
#include "feature/feature/error.h"
#include "util/io.h"
#include "feature/core/io.h"
#include "util/vector.h"
#include "util/vf_mesh.h"

#include <igl/readOBJ.h>
#include <igl/writeOBJ.h>
#include <CLI/CLI.hpp>
#include <filesystem>

#ifdef ENABLE_VISUALIZATION
#include "polyscope/polyscope.h"
#include "polyscope/surface_mesh.h"
#include "polyscope/curve_network.h"
#include "imgui.h"
#endif

using namespace Penner;
using namespace Penner::Holonomy;
using namespace Penner::Feature;

// write the uv layout as a planar obj mesh with z = 0
void write_layout(const std::string& filename, const Eigen::MatrixXd& uv, const Eigen::MatrixXi& FT)
{
    Eigen::MatrixXd V_layout = Eigen::MatrixXd::Zero(uv.rows(), 3);
    V_layout.leftCols(2) = uv.leftCols(2);
    igl::writeOBJ(filename, V_layout, FT);
    spdlog::info("Wrote layout to {}", filename);
}

// write the seam edges as an obj curve network
void write_seam_edges(
    const std::string& filename,
    const Eigen::MatrixXd& V_seams,
    const Eigen::MatrixXi& E_seams)
{
    write_edges(filename, V_seams, E_seams);
    spdlog::info("Wrote seams to {}", filename);
}

int main(int argc, char* argv[])
{
    // Get command line arguments
    CLI::App app{"View a quad mesh"};
    std::string mesh_filename = "";
    std::string layout_filename = "";
    std::string seams_filename = "";
    bool show_layout = false;
    bool show_seams = false;
    bool no_viewer = false;

    // IO Parameters
    app.add_option("--mesh", mesh_filename, "Mesh filepath")->check(CLI::ExistingFile)->required();
    app.add_flag("--show_layout", show_layout, "Show layout of parametrization");
    app.add_flag("--show_seams", show_seams, "Show seam edges of parametrization");
    app.add_option("--layout_output", layout_filename, "Write layout of parametrization to obj");
    app.add_option("--seams_output", seams_filename, "Write seam edges of parametrization to obj");
    app.add_flag("--no_viewer", no_viewer, "Only write outputs; do not open the viewer");
    CLI11_PARSE(app, argc, argv);

    spdlog::set_level(spdlog::level::debug);

    // Get input mesh
    Eigen::MatrixXd V, uv, N;
    Eigen::MatrixXi F, FT, FN;
    spdlog::info("Using mesh at {}", mesh_filename);
    igl::readOBJ(mesh_filename, V, uv, N, F, FT, FN);

    // get tagged feature edges
    std::vector<VertexEdge> feature_edges = load_mesh_edges(mesh_filename);

    // infer seam edges from parametrization connectivity
    Eigen::MatrixXi F_is_seam = find_seams(F, FT);
    auto [V_seams, E_seams] = generate_edges(V, F, F_is_seam);

    // optional file outputs
    if (!layout_filename.empty()) write_layout(layout_filename, uv, FT);
    if (!seams_filename.empty()) write_seam_edges(seams_filename, V_seams, E_seams);
    if (no_viewer) return 0;

#ifdef ENABLE_VISUALIZATION
    // view seamless parametrization
    view_seamless_parameterization(V, F, uv, FT, "seamless mesh", false);

    // show feature edges if any are tagged
    if (feature_edges.size() > 0)
    {
        // compute feature alignment error
        std::vector<double> feature_alignment = compute_feature_alignment(F, uv, FT, feature_edges);
        spdlog::info("Maximum feature alignment: {}", vector_max(feature_alignment));

        // plot edges
        Eigen::MatrixXi E = compute_edge_matrix(feature_edges);
        auto [VN, EN] = remove_unreferenced(V, E);
        polyscope::registerCurveNetwork("features", VN, EN);
    }

    // register optional structures lazily so the 2D layout does not affect the scene
    // extents unless it is requested
    auto update_layout = [&]() {
        if (show_layout && !polyscope::hasSurfaceMesh("layout")) {
            polyscope::registerSurfaceMesh2D("layout", uv, FT);
        }
        if (polyscope::hasSurfaceMesh("layout")) {
            polyscope::getSurfaceMesh("layout")->setEnabled(show_layout);
        }
    };
    auto update_seams = [&]() {
        if (show_seams && !polyscope::hasCurveNetwork("seams")) {
            polyscope::registerCurveNetwork("seams", V_seams, E_seams);
        }
        if (polyscope::hasCurveNetwork("seams")) {
            polyscope::getCurveNetwork("seams")->setEnabled(show_seams);
        }
    };
    update_layout();
    update_seams();

    // default output paths for GUI writes
    std::string mesh_stem = std::filesystem::path(mesh_filename).replace_extension("").string();
    if (layout_filename.empty()) layout_filename = mesh_stem + "_layout.obj";
    if (seams_filename.empty()) seams_filename = mesh_stem + "_seams.obj";

    // GUI controls
    polyscope::state::userCallback = [&]() {
        if (ImGui::Checkbox("Show layout", &show_layout)) update_layout();
        ImGui::SameLine();
        if (ImGui::Button("Write layout")) write_layout(layout_filename, uv, FT);

        if (ImGui::Checkbox("Show seams", &show_seams)) update_seams();
        ImGui::SameLine();
        if (ImGui::Button("Write seams")) write_seam_edges(seams_filename, V_seams, E_seams);
    };

    polyscope::show();
#else
    spdlog::warn("Visualization disabled; rebuild with ENABLE_VISUALIZATION to view");
#endif
}
