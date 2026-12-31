#include <cassert>
#include <algorithm>

#include "RenderGraph.hpp"

#include "Utils/Logging.h"
#include "Pass.hpp"

using namespace wallpaper::rg;

RenderGraph::RenderGraph() {}

PassNode* RenderGraph::getPassNode(NodeID id) const {
    return id < m_dg.NodeNum() ? dynamic_cast<PassNode*>(m_dg.GetNode(id)) : nullptr;
}

TexNode* RenderGraph::getTexNode(NodeID id) const {
    return id < m_dg.NodeNum() ? dynamic_cast<TexNode*>(m_dg.GetNode(id)) : nullptr;
}

Pass* RenderGraph::getPass(NodeID id) const {
    auto* node = getPassNode(id);
    return node ? node->m_pass.get() : nullptr;
}

std::shared_ptr<Pass> RenderGraph::getPassShared(NodeID id) const {
    auto* node = getPassNode(id);
    return node ? node->m_pass : nullptr;
}

bool RenderGraph::replacePass(NodeID id, std::shared_ptr<Pass> pass) {
    auto* node = getPassNode(id);
    if (!node || !node->m_pass || !pass) return false;
    node->m_pass = std::move(pass);
    return true;
}

bool RenderGraph::renameTexture(const std::string& from, const std::string& to,
                                const std::function<bool(Pass&)>& accept) {
    auto entry = m_key_texnode.find(from);
    if (entry == m_key_texnode.end() || from == to) return true;
    if (m_key_texnode.contains(to)) return false;

    // Keep every version and its final reader in place. A pass with a different
    // binding contract vetoes the move before any graph keys are changed.
    const auto check = [&](PassNode* node) {
        return !node || node->type() == PassNode::Type::Virtual || accept(*node->m_pass);
    };
    for (auto* tex = entry->second; tex; tex = tex->preVer()) {
        if (!check(tex->writer())) return false;
        for (const auto id : m_dg.GetNodeOut(tex->ID())) {
            if (!check(getPassNode(id))) return false;
        }
    }
    for (auto* tex = entry->second; tex; tex = tex->preVer()) {
        if (tex->name() == from) tex->setName(to);
        tex->setKey(to);
    }
    auto handle = m_key_texnode.extract(entry);
    handle.key() = to;
    m_key_texnode.insert(std::move(handle));
    return true;
}

std::vector<NodeID> RenderGraph::topologicalOrder() const {
    auto nodes = m_dg.TopologicalOrder();
    std::erase_if(nodes, [this](NodeID id) {
        const auto* node = getPassNode(id);
        return !node || node->type() == PassNode::Type::Virtual;
    });
    return nodes;
}

RenderGraphBuilder::RenderGraphBuilder(RenderGraph& rg):m_rg(rg) {};

void  RenderGraphBuilder::setWorkPassNode(PassNode* node) {
    m_passnode_wip = node;
}

void RenderGraphBuilder::markSelfWrite(TexNode* tex) {
    if(tex->version() > 0) return;
    m_rg.addPass<VirtualPass>("virtual pass", PassNode::Type::Virtual, [tex](RenderGraphBuilder& builder, auto&) {
        builder.write(tex);
    });
}
void RenderGraphBuilder::markVirtualWrite(TexNode* tex) {
    if(tex->version() > 0 || tex->writer() != nullptr) return;
    m_rg.addPass<VirtualPass>("virtual pass", PassNode::Type::Virtual, [tex](RenderGraphBuilder& builder, auto&) {
        builder.write(tex);
    });
}

TexNode* RenderGraphBuilder::createTexNode(const TexNode::Desc& desc, bool write) {
    // The graph owns each node for its entire lifetime. Keep a direct pointer to
    // the latest generation so a read or write requires a single key lookup.
    auto& current = m_rg.m_key_texnode[desc.key];
    if (!current) {
        current = TexNode::addTexNode(m_rg.m_dg, desc);
    } else if (write) {
        // A read can refer to retained contents before the first writer of this frame.
        // Give every write a successor so earlier readers keep their original input.
        current = TexNode::addNewVersion(m_rg.m_dg, current);
    }
    return current;
}

void RenderGraphBuilder::read(TexNode* texnode) {
    m_rg.m_dg.Connect(texnode->ID(), m_passnode_wip->ID());

    // reader before all new version's writer
    auto* next = texnode->nextVer();
    if(next != nullptr && next->m_writer != nullptr) {
        m_rg.m_dg.Connect(m_passnode_wip->ID(), next->m_writer->ID());
    }
}

void RenderGraphBuilder::dependOn(const PassNode& predecessor) {
    // Ordered operations can affect disjoint images. Represent their execution dependency
    // directly instead of inventing a sampled texture and changing its final-reader lifetime.
    m_rg.m_dg.Connect(predecessor.ID(), m_passnode_wip->ID());
}

void RenderGraphBuilder::write(TexNode* node) {
    // after all old reader
    if(node->version() > 0) {
        auto* old = node->preVer();
        const auto& outs = m_rg.m_dg.GetNodeOut(old->ID());
        // after reader
        for(auto id:outs) {
            if (m_rg.getPassNode(id)) {
                m_rg.m_dg.Connect(id, m_passnode_wip->ID());
            }
        }
        // after old tex if no old reader
        if(outs.empty())
            m_rg.m_dg.Connect(old->ID(), m_passnode_wip->ID());
    }
    m_rg.m_dg.Connect(m_passnode_wip->ID(), node->ID());
    node->setWriter(m_passnode_wip);
}


const PassNode& RenderGraphBuilder::workPassNode() const {
    return *m_passnode_wip;
}

std::vector<std::vector<TexNode*>> RenderGraph::getLastReadTexs(std::span<const NodeID> nodes) const {
    // A texture version points directly to its readers. Rank the scheduled passes
    // once, then visit each texture's outgoing edges once instead of scanning the
    // entire dependency graph for the inputs of every pass. Zero excludes virtual
    // writers, version edges and any passes omitted from this execution order.
    std::vector<size_t> rank(m_dg.NodeNum(), 0);
    for (size_t i = 0; i < nodes.size(); ++i) rank[nodes[i]] = i + 1;

    std::vector<std::vector<TexNode*>> result(nodes.size());
    for (NodeID id = 0; id < m_dg.NodeNum(); ++id) {
        auto* tex = getTexNode(id);
        if (!tex) continue;
        size_t last = 0;
        for (const auto reader : m_dg.GetNodeOut(id)) last = std::max(last, rank[reader]);
        if (last != 0) result[last - 1].push_back(tex);
    }
    return result;
}
