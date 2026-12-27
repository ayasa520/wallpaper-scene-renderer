#include "Looper/Looper.hpp"

#include <chrono>
#include <cstdlib>
#include <future>
#include <vector>

using namespace wallpaper::looper;

namespace
{
constexpr uint32_t motion = 1, button = 2, flush = 3;

struct Receiver : Handler {
    std::vector<int32_t> positions;
    std::promise<void> finished;

    void onMessageReceived(const std::shared_ptr<Message>& message) override {
        if (message->what() == flush) {
            finished.set_value();
            return;
        }
        int32_t position;
        if (!message->findInt32("position", &position)) std::abort();
        positions.push_back(position);
    }
};
} // namespace

int main() {
    auto loop = std::make_shared<Looper>();
    // Shutdown may arrive before the newly created worker gets any CPU time.
    // Every stop must leave the same looper ready for another start.
    for (int i = 0; i < 32; ++i) {
        if (loop->start() != status_t::OK) return 1;
        loop->stop();
    }
    auto a = std::make_shared<Receiver>();
    auto b = std::make_shared<Receiver>();
    loop->registerHandler(a);
    loop->registerHandler(b);
    auto done = a->finished.get_future();
    auto post = [](const std::shared_ptr<Receiver>& target, uint32_t event, int32_t x,
                   Delivery mode = Delivery::LatestConsecutive) {
        auto message = Message::create(event, target);
        message->setInt32("position", x);
        if (message->post(mode) != status_t::OK) std::abort();
    };

    // Preload the queue to simulate a slow frame without racing the consumer thread.
    for (int i = 1; i <= 1000; ++i) post(a, motion, i);
    post(a, button, 1001, Delivery::All);
    post(a, motion, 1002);
    post(a, motion, 1003);
    post(b, motion, 1004);
    post(a, motion, 1005, Delivery::All);
    post(a, motion, 1006);
    post(a, button, 1007);
    post(a, flush, 0, Delivery::All);
    if (loop->start() != status_t::OK ||
        done.wait_for(std::chrono::seconds(5)) != std::future_status::ready) return 1;
    loop->stop();
    return a->positions == std::vector<int32_t> { 1000, 1001, 1003, 1005, 1006, 1007 } &&
           b->positions == std::vector<int32_t> { 1004 } ? 0 : 1;
}
