#include "RenderGraph/Pass.hpp"
#include "RenderGraph/RenderGraph.hpp"

#include <array>
#include <cassert>

using namespace wallpaper::rg;

int main() {
    RenderGraph graph;
    TexNode *first = nullptr, *second = nullptr, *unused = nullptr;
    const TexNode::Desc color { "color", "color", TexNode::TexType::Temp };
    auto* writer = graph.addPass<VirtualPass>("writer", PassNode::Type::Clear,
        [&](RenderGraphBuilder& builder, auto&) {
            first = builder.createTexNode(color, true);
            builder.write(first);
            unused = builder.createTexNode({ "other", "other", TexNode::TexType::Temp }, true);
            builder.write(unused);
        });
    auto read_first = [&](RenderGraphBuilder& builder, auto&) { builder.read(first); };
    auto* a = graph.addPass<VirtualPass>("a", PassNode::Type::Copy, read_first);
    auto* b = graph.addPass<VirtualPass>("b", PassNode::Type::Copy, read_first);
    auto* rewrite = graph.addPass<VirtualPass>("rewrite", PassNode::Type::Clear,
        [&](RenderGraphBuilder& builder, auto&) {
            builder.dependOn(*writer);
            second = builder.createTexNode(color, true);
            builder.write(second);
        });
    auto* c = graph.addPass<VirtualPass>("c", PassNode::Type::Copy,
        [&](RenderGraphBuilder& builder, auto&) {
            builder.read(second);
            builder.read(second);
        });
    // Independent readers can execute in either order. A later version of the
    // same key has its own lifetime, and a writer alone never consumes a texture.
    const auto readers = graph.getLastReadTexs(
        std::array { writer->ID(), b->ID(), a->ID(), rewrite->ID(), c->ID() });
    assert(readers.size() == 5 && readers[0].empty() && readers[1].empty());
    assert(readers[2] == std::vector { first });
    assert(readers[3].empty() && readers[4] == std::vector { second });
    const auto partial = graph.getLastReadTexs(std::array { writer->ID(), b->ID() });
    assert(partial[0].empty() && partial[1] == std::vector { first });
    assert(graph.getLastReadTexs({}).empty());
}
