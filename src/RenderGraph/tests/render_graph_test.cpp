#include "RenderGraph/Pass.hpp"
#include "RenderGraph/RenderGraph.hpp"

#include <array>
#include <cassert>

using namespace wallpaper::rg;

static void check_initial_reads() {
    RenderGraph graph;
    const TexNode::Desc image { "image", "image", TexNode::TexType::Temp };
    const TexNode::Desc scratch { "scratch", "scratch", TexNode::TexType::Temp };
    const auto seed = [&](const TexNode& target) { return target.key() == image.key; };
    TexNode* source {};
    auto* prepare = graph.addPass<VirtualPass>("prepare", PassNode::Type::Clear,
        [&](RenderGraphBuilder& builder, auto&) {
            source = builder.createTexNode(scratch, true);
            builder.write(source);
        });
    const auto sample = [&](RenderGraphBuilder& builder, auto&) {
        auto* input = builder.createTexNode(image);
        builder.markVirtualWrite(input);
        builder.read(input);
    };
    auto* reader = graph.addPass<VirtualPass>("reader", PassNode::Type::CustomShader, sample);
    auto* writer = graph.addPass<VirtualPass>("writer", PassNode::Type::CustomShader,
        [&](RenderGraphBuilder& builder, auto&) {
            builder.read(source);
            builder.write(builder.createTexNode(image, true));
        });
    auto* later = graph.addPass<VirtualPass>("later", PassNode::Type::CustomShader, sample);
    const auto order = graph.topologicalOrder();
    const std::array ready { prepare->ID(), reader->ID(), writer->ID(), later->ID() };
    const std::array late { reader->ID(), prepare->ID(), writer->ID(), later->ID() };
    const std::vector initial { prepare->ID(), writer->ID(), reader->ID(), later->ID() };
    assert(graph.initialOrder(ready, seed) == initial);
    assert(graph.initialOrder(late, seed).empty());
    assert(graph.initialOrder(ready, [](const TexNode&) { return false; }).empty());
    assert(graph.topologicalOrder() == order);
    graph.afterBuild(writer->ID(), [&](RenderGraphBuilder& builder, Pass&) {
        builder.dependOn(*reader);
        return true;
    });
    assert(graph.initialOrder(ready, seed).empty());

    // Sampling the source again along a feedback path needs the initial
    // transparent history. A second writer also prevents early publication.
    RenderGraph feedback;
    auto* early = feedback.addPass<VirtualPass>("read", PassNode::Type::CustomShader,
        [&](RenderGraphBuilder& builder, auto& desc) {
            sample(builder, desc);
            source = builder.createTexNode(scratch, true);
            builder.write(source);
        });
    auto* publish = feedback.addPass<VirtualPass>("publish", PassNode::Type::CustomShader,
        [&](RenderGraphBuilder& builder, auto&) {
            builder.read(source);
            builder.write(builder.createTexNode(image, true));
        });
    assert(feedback.initialOrder(std::array { early->ID(), publish->ID() }, seed).empty());
    auto* overwrite = feedback.addPass<VirtualPass>("clear", PassNode::Type::Clear,
        [&](RenderGraphBuilder& builder, auto&) {
            builder.write(builder.createTexNode(image, true));
        });
    assert(feedback.initialOrder(std::array { early->ID(), publish->ID(), overwrite->ID() },
                                 seed).empty());
}

int main() {
    check_initial_reads();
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

    // A rename may move all generations together, but must never merge distinct
    // lifetimes, skip a vetoed reader or change the scheduled order.
    const auto order = graph.topologicalOrder();
    const auto accept = [](Pass&, const auto&) { return true; };
    assert(!graph.renameTextures({ { "color", "other" } }, accept));
    assert(!graph.renameTextures({ { "color", "resized" }, { "other", "resized" } }, accept));
    const wallpaper::StringMap<std::string> swap { { "color", "other" }, { "other", "color" } };
    assert(!graph.renameTextures(swap, [&](Pass& pass, const auto&) {
        return &pass != graph.getPass(a->ID());
    }));
    assert(first->key() == "color" && second->key() == "color" && unused->key() == "other");
    assert(graph.renameTextures(swap, accept));
    assert(first->key() == "other" && second->key() == "other" && unused->key() == "color");
    assert(first->nextVer() == second && graph.topologicalOrder() == order);
    assert(graph.renameTextures(swap, accept));
    assert(first->name() == "color" && second->name() == "color");

    // Nested virtual writers participate in dependency traversal but contribute
    // no submitted pass. Replacing a retained pass preserves its graph identity.
    RenderGraph nested;
    TexNode* input = nullptr;
    auto* reader = nested.addPass<VirtualPass>("reader", PassNode::Type::Copy,
        [&](RenderGraphBuilder& builder, auto&) {
            input = builder.createTexNode(color);
            builder.markVirtualWrite(input);
            builder.read(input);
        });
    assert(nested.topologicalOrder() == std::vector { reader->ID() });
    assert(nested.getPassNode(reader->ID()) == reader);
    assert(nested.getTexNode(reader->ID()) == nullptr);
    assert(nested.getTexNode(input->ID()) == input);
    assert(nested.getPass(input->ID()) == nullptr);
    auto original = nested.getPassShared(reader->ID());
    auto replacement = std::make_shared<VirtualPass>(VirtualPass::Desc {});
    assert(!nested.replacePass(input->ID(), replacement));
    assert(!nested.replacePass(reader->ID(), {}));
    assert(nested.replacePass(reader->ID(), replacement));
    assert(original && original != replacement);
    assert(nested.getPass(reader->ID()) == replacement.get());
    assert(nested.afterBuild(reader->ID(), [&](RenderGraphBuilder& builder, Pass& pass) {
        return &builder.workPassNode() == reader && &pass == replacement.get();
    }));
}
