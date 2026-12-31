#pragma once

#include "PassNode.hpp"

#include "TexNode.hpp"
#include "Core/MapSet.hpp"
#include <memory>
#include <span>
#include <functional>

namespace wallpaper
{
namespace rg
{

class Pass;
class RenderGraph;
class RenderGraphBuilder {
public:
    RenderGraphBuilder(RenderGraph&);

    TexNode*        createTexNode(const TexNode::Desc&, bool write = false);
    void            read(TexNode*);
    void            write(TexNode*);
    void            dependOn(const PassNode&);
    const PassNode& workPassNode() const;
    void            setWorkPassNode(PassNode*);
    void            markSelfWrite(TexNode*);
    void            markVirtualWrite(TexNode*);

private:
    RenderGraph& m_rg;
    PassNode*    m_passnode_wip { nullptr };
};

class RenderGraph {
public:
    RenderGraph();

    PassNode* getPassNode(NodeID) const;
    TexNode*  getTexNode(NodeID) const;
    Pass*     getPass(NodeID) const;
    std::shared_ptr<Pass> getPassShared(NodeID) const;
    bool                  replacePass(NodeID, std::shared_ptr<Pass>);
    bool renameTextures(const StringMap<std::string>& names,
                        const std::function<bool(Pass&, const std::string&)>& accept);

    // Feedback index changes belong to submitted frames. Graph construction and pipeline
    // warm-up may run repeatedly without drawing, so they only describe these state commits.
    // A graph carrying commits must prepare its complete pass sequence before submission.
    void onFrameSubmitted(std::function<void()> callback) {
        m_frame_submitted_callbacks.push_back(std::move(callback));
    }
    const std::vector<std::function<void()>>& frameSubmittedCallbacks() const {
        return m_frame_submitted_callbacks;
    }

    // all render pass
    std::vector<NodeID>                topologicalOrder() const;
    // Returns an empty override when the ordinary schedule also works without history.
    std::vector<NodeID> initialOrder(std::span<const NodeID> nodes,
                                     const std::function<bool(const TexNode&)>& can_seed) const;
    std::vector<std::vector<TexNode*>> getLastReadTexs(std::span<const NodeID>) const;

    void ToGraphviz(std::string_view path) const { m_dg.ToGraphviz(path); };

    template<typename CB>
    bool afterBuild(NodeID pass_node_id, CB&& callback) {
        auto* pass_node = getPassNode(pass_node_id);
        if (!pass_node || !pass_node->m_pass) return false;
        RenderGraphBuilder builder(*this);
        builder.setWorkPassNode(pass_node);
        return callback(builder, *pass_node->m_pass);
    }

    template<typename TPass, typename CB>
    PassNode* addPass(std::string_view name, PassNode::Type type, CB&& callback) {
        using Desc = typename TPass::Desc;

        auto* node = PassNode::addPassNode(m_dg, type);
        node->setName(name);
        RenderGraphBuilder builder(*this);
        builder.setWorkPassNode(node);
        Desc desc {};
        callback(builder, desc);
        node->m_pass = std::make_shared<TPass>(desc);
        return node;
    }

private:
    friend class RenderGraphBuilder;
    DependencyGraph m_dg;
    StringMap<TexNode*> m_key_texnode;
    std::vector<NodeID> m_ordered_passes;
    std::vector<std::function<void()>> m_frame_submitted_callbacks;
};

} // namespace rg
} // namespace wallpaper
