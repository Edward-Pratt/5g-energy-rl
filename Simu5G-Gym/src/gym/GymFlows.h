#pragma once
//
// GymFlows: per-flow frame accounting for the version 2 measurements.
//
// A flow is one CBR sender and the UE it sends to, keyed by (UE name, sender port).
// The sender's frame ids count up from 0, one per packet, so the i-th packet a
// sender emits is frame i. Each frame is resolved once it is `deadline` old:
// received in time, or lost (never arrived, or arrived later than the deadline).
// A flow is in outage when its sender is active and nothing has been delivered
// since a frame that is already past the deadline.
//

#include <omnetpp.h>
#include <map>
#include <string>
#include <unordered_map>
#include <vector>

struct FlowTick {
    long resolved = 0;      // frames that reached the deadline this tick
    long lost = 0;          // of those, not delivered in time
    long delivered = 0;     // packets that arrived this tick
    bool outage = false;    // some active flow is starved
    double outageAge = 0.0; // s since the oldest undelivered frame of a starved flow
};

class GymFlows
{
public:
    void onSent(const omnetpp::cComponent *sender, omnetpp::simtime_t now);
    void onDelivered(const omnetpp::cComponent *ueUdp, int srcPort, long frameId, omnetpp::simtime_t now);
    FlowTick take(omnetpp::simtime_t now, double deadline, double tickInterval);

private:
    struct Flow {
        std::vector<double> sentAt;   // per frame id
        std::vector<char> got;        // delivered within the deadline
        size_t resolved = 0;          // frames before this index are resolved
        long maxGot = -1;             // highest frame id delivered
        double lastSent = -1.0;
    };
    using Key = std::pair<std::string, int>;

    std::map<Key, Flow> flows;
    std::unordered_map<const omnetpp::cComponent *, Flow *> bySender;
    long deliveredThisTick = 0;

    Flow &flow(const Key &k) { return flows[k]; }
};
