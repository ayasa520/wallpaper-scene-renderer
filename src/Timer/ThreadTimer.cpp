#include "ThreadTimer.hpp"

#include <cassert>

using namespace wallpaper;
using micros = std::chrono::microseconds;

ThreadTimer::ThreadTimer(std::function<void()> cb): m_callback(cb) {}
ThreadTimer::~ThreadTimer() { Stop(); }

bool ThreadTimer::Running() const { return m_running; }

void ThreadTimer::SetInterval(micros interval) {
    std::lock_guard lock(m_cond_mutex);
    if (interval == m_interval) return;
    m_interval = interval;
    m_condition.notify_one();
}

void ThreadTimer::Start() {
    std::unique_lock<std::mutex> lock(m_op_mutex);

    if (Running()) return;
    // Publish the running state before the worker starts. Starting the thread first allowed it to
    // observe the default false value and exit before Start() stored true, making frame scheduling
    // dependent on an avoidable launch race.
    m_running = true;
    m_timer_thread = std::thread([this]() {
        using Clock = std::chrono::steady_clock;
        auto deadline = Clock::now();
        std::unique_lock lock(m_cond_mutex);
        while (Running()) {
            const auto interval = m_interval;
            deadline += interval;
            if (m_condition.wait_until(lock, deadline, [this, interval] {
                    return !Running() || m_interval != interval;
                })) {
                deadline = Clock::now();
                continue;
            }
            lock.unlock();
            if (m_callback) m_callback();
            lock.lock();

            // Preserve the cadence across scheduler and callback overhead.
            // After a missed interval, resume from now without a burst of ticks.
            const auto now = Clock::now();
            if (now >= deadline + interval) deadline = now;
        }
    });
}

void ThreadTimer::Stop() {
    std::unique_lock<std::mutex> lock(m_op_mutex);
    assert(std::this_thread::get_id() != m_timer_thread.get_id());

    if (! Running()) return;
    m_running = false;

    {
        std::unique_lock<std::mutex> lock(m_cond_mutex);
        m_condition.notify_all();
    }

    if (m_timer_thread.joinable()) {
        m_timer_thread.join();
    }
}
