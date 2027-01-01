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

bool RenderGraph::renameTextures(const StringMap<std::string>& names,
                                 const std::function<bool(Pass&, const std::string&)>& accept) {
    // Validate every version and reader before editing the graph. An occupied
    // name is available only when its own writer is moving in this batch.
    StringMap<TexNode*> moved;
    for (const auto& [from, to] : names) {
        if (m_key_texnode.contains(to) && !names.contains(to)) return false;
        const auto entry = m_key_texnode.find(from);
        if (entry == m_key_texnode.end()) continue;
        if (!moved.try_emplace(to, entry->second).second) return false;
        const auto check = [&](PassNode* node) {
            return !node || node->type() == PassNode::Type::Virtual || accept(*node->m_pass, from);
        };
        for (auto* tex = entry->second; tex; tex = tex->preVer()) {
            if (!check(tex->writer())) return false;
            for (const auto id : m_dg.GetNodeOut(tex->ID())) {
                if (!check(getPassNode(id))) return false;
            }
        }
    }

    // Detach all old keys first so a cycle of renames never loses a writer.
    for (const auto& [from, _] : names) m_key_texnode.erase(from);
    for (const auto& [to, latest] : moved) {
        for (auto* tex = latest; tex; tex = tex->preVer()) {
            if (tex->name() == tex->key()) tex->setName(to);
            tex->setKey(to);
        }
    }
    m_key_texnode.merge(moved);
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

// Zero excludes virtual writers, texture edges and passes omitted from a partial schedule.
static std::vector<size_t> PassRanks(size_t node_count, std::span<const NodeID> nodes) {
    std::vector<size_t> rank(node_count, 0);
    for (size_t i = 0; i < nodes.size(); ++i) rank[nodes[i]] = i + 1;
    return rank;
}

std::vector<NodeID> RenderGraph::initialOrder(
    std::span<const NodeID> nodes, const std::function<bool(const TexNode&)>& can_seed) const {
    // A read before the first real write ordinarily sees the previous frame. On
    // startup there is no history. A single, independent private writer can run
    // just before its first reader without replaying the scene or its scripts.
    const auto rank = PassRanks(m_dg.NodeNum(), nodes);
    std::vector<size_t> before(m_dg.NodeNum(), 0);
    bool pending = false;
    for (const auto& [_, output] : m_key_texnode) {
        if (!output->writer() || output->version() != 1) continue;
        const auto* prior = output->preVer();
        if (!prior->writer() || prior->writer()->type() != PassNode::Type::Virtual) continue;
        const auto writer = output->writer()->ID();
        if (!rank[writer] || m_dg.GetNodeOut(writer).size() != 1 || !can_seed(*output)) continue;
        size_t first = rank[writer];
        for (const auto reader : m_dg.GetNodeOut(prior->ID()))
            first = std::min(first, rank[reader]);
        if (first == 0 || first == rank[writer]) continue;
        before[writer] = first;
        pending = true;
    }
    if (!pending) return {};

    // Explicit pass ordering and shared output lifetimes take precedence.
    for (const auto ordered : m_ordered_passes) before[ordered] = 0;
    // Only shorten input lifetimes. A writer that needs later work, including
    // a feedback path through its own reader, stays at its original position.
    for (NodeID id = 0; id < m_dg.NodeNum(); ++id) {
        const auto* input = getTexNode(id);
        if (!input || (input->type() == TexNode::TexType::Imported && !input->writer())) continue;
        const auto ready = input->writer() ? rank[input->writer()->ID()] : 0;
        for (const auto consumer : m_dg.GetNodeOut(id)) {
            if (before[consumer] != 0 && (ready == 0 || ready >= before[consumer]))
                before[consumer] = 0;
        }
    }
    // A history reader cannot move (its input has rank zero). Insert eligible
    // writers in their existing order, leaving all other passes in place.
    if (std::ranges::none_of(before, [](size_t index) { return index != 0; })) return {};
    std::vector<std::vector<NodeID>> insertions(nodes.size());
    for (const auto id : nodes)
        if (before[id]) insertions[before[id] - 1].push_back(id);
    std::vector<NodeID> initial;
    initial.reserve(nodes.size());
    for (size_t i = 0; i < nodes.size(); ++i) {
        const auto& writers = insertions[i];
        initial.insert(initial.end(), writers.begin(), writers.end());
        if (!before[nodes[i]]) initial.push_back(nodes[i]);
    }
    return initial;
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
    m_rg.m_ordered_passes.push_back(m_passnode_wip->ID());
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
    // entire dependency graph for the inputs of every pass.
    const auto rank = PassRanks(m_dg.NodeNum(), nodes);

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
