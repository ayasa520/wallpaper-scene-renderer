#include "SceneWallpaper.hpp"

#include <chrono>
#include <cstdio>
#include <future>
#include <memory>
#include <utility>

using namespace wallpaper;
using namespace std::chrono_literals;

namespace
{
// Replacing a callback releases its last capture inside the message handler.
// Hold that dispatch open while the owner destroys the scene. The timeout lets
// a synchronous shutdown finish without needing a GPU or a second test thread.
struct HoldDispatch {
    std::promise<void>& entered;
    std::promise<void>& exited;
    std::future<void>   owner_returned;

    ~HoldDispatch() {
        exited.set_value_at_thread_exit();
        entered.set_value();
        owner_returned.wait_for(100ms);
    }
};

bool joinsWorker(bool render) {
    std::promise<void> entered, exited, returned;
    auto worker_exit = exited.get_future();
    auto scene = std::make_unique<SceneWallpaper>();
    if (!scene->init()) return false;

    auto hold = std::make_shared<HoldDispatch>(entered, exited, returned.get_future());
    if (render) {
        scene->setOffscreenFrameReadyCallback([hold = std::move(hold)](uint32_t) {});
        scene->setOffscreenFrameReadyCallback({});
    } else {
        scene->setPropertyObject(PROPERTY_LOAD_ERROR_CALLBACK,
            std::make_shared<SceneLoadErrorCallback>(
                [hold = std::move(hold)](const std::string&) {}));
        scene->setPropertyObject(PROPERTY_LOAD_ERROR_CALLBACK, {});
    }

    entered.get_future().wait();
    scene.reset();
    const bool joined = worker_exit.wait_for(0s) == std::future_status::ready;
    returned.set_value();
    worker_exit.wait();
    return joined;
}
} // namespace

int main() {
    for (bool render : { false, true }) {
        if (!joinsWorker(render)) {
            std::fprintf(stderr, "Scene destroyed before the %s looper exited\n",
                         render ? "render" : "main");
            return 1;
        }
    }
    return 0;
}
