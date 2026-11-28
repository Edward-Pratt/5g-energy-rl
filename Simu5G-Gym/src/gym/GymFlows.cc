//
// GymFlows.cc: see GymFlows.h.
//

#include "GymFlows.h"

#include <algorithm>

using namespace omnetpp;

void GymFlows::onSent(const cComponent *sender, simtime_t now)
{
    auto it = bySender.find(sender);
    Flow *f;
    if (it == bySender.end()) {
        // CbrSender: destAddress names the UE module ("ue[0]"), localPort is the source port.
        Key k{sender->par("destAddress").stdstringValue(),
              static_cast<int>(sender->par("localPort").intValue())};
        f = &flow(k);
        bySender[sender] = f;
    }
    else {
        f = it->second;
    }
    f->sentAt.push_back(now.dbl());
    f->got.push_back(0);
    f->lastSent = now.dbl();
}

void GymFlows::onDelivered(const cComponent *ueUdp, int srcPort, long frameId, simtime_t now)
{
    ++deliveredThisTick;
    auto it = flows.find(Key{ueUdp->getParentModule()->getFullName(), srcPort});
    if (it == flows.end()) return;
    Flow &f = it->second;
    if (frameId < 0 || frameId >= static_cast<long>(f.sentAt.size())) return;
    f.maxGot = std::max(f.maxGot, frameId);
    if (static_cast<size_t>(frameId) >= f.resolved)   // otherwise it is already counted lost
        f.got[frameId] = 1;
}

FlowTick GymFlows::take(simtime_t nowT, double deadline, double tickInterval)
{
    FlowTick t;
    const double now = nowT.dbl();
    for (auto &kv : flows) {
        Flow &f = kv.second;
        while (f.resolved < f.sentAt.size() && f.sentAt[f.resolved] <= now - deadline) {
            if (!f.got[f.resolved]) ++t.lost;
            ++t.resolved;
            ++f.resolved;
        }
        const bool active = f.lastSent > now - tickInterval;
        const size_t first = static_cast<size_t>(f.maxGot + 1);
        if (active && first < f.sentAt.size() && f.sentAt[first] <= now - deadline) {
            t.outage = true;
            t.outageAge = std::max(t.outageAge, now - f.sentAt[first]);
        }
    }
    t.delivered = deliveredThisTick;
    deliveredThisTick = 0;
    return t;
}
