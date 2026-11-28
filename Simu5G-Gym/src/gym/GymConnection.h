#pragma once

#include <zmq.hpp>
#include <omnetpp.h>
#include "protobuf/veinsgym.pb.h"
#include "GymMetrics.h"
#include <cstdint>

// Forward declarations
class GymEnergyConsumer;
namespace simu5g {
    class LtePhyEnb;
}

// The gym environment: every tick it measures (GymMetrics), scores (GymReward),
// sends the observation to the agent and applies the action it gets back.
class GymConnection : public omnetpp::cSimpleModule
{
public:
    void initialize()    override;
    void handleMessage(omnetpp::cMessage *msg) override;
    void finish()        override;
    ~GymConnection()     override;

private:
    // ── ZMQ ──────────────────────────────────────────────────────────────────
    zmq::context_t context { 1 };
    zmq::socket_t  socket  { context, zmq::socket_type::req };

    veinsgym::proto::Reply communicate(const veinsgym::proto::Request &request);
    void sendShutdown();

    omnetpp::cMessage *tick = nullptr;

    // Member (not static local) so it resets in every initialize() call.
    uint64_t stepId = 1;

    // 1: the dissertation's measurements and observation; 2: fixed ones (GymMetrics.h).
    int metricsVersion = 1;
    GymMetrics metrics;

    // ── Energy model ──────────────────────────────────────────────────────────
    omnetpp::simtime_t lastEnergyT;
    double energyJ         = 0.0;  // cumulative energy consumed (J)
    double stepEnergyJ     = 0.0;  // energy consumed in the last tick (J)
    double deliveredBits   = 0.0;  // cumulative bits delivered to UEs

    // Only the gNB PHY is controlled by the agent.
    // UE TX power is fixed by omnetpp.ini (**.ueTxPower) and never modified.
    simu5g::LtePhyEnb  *gnbPhy         = nullptr;
    GymEnergyConsumer  *energyConsumer = nullptr;

    double mAction            = 1.0;   // last multiplier received from agent [0, 2]
    double currentTxPowerDbm  = 0.0;   // current gNB TX power (dBm)

    bool shutdownSent  = false;

    void applyMultiplier(double m);  // set gNB TX power from agent multiplier
    void applyAction(int a);         // discrete action → all server sender apps
    void updateEnergy();             // compute stepEnergyJ for this tick
    int  getNumUE() const;           // read numUe from top-level network module
    void addObservation(veinsgym::proto::Box *box, const TickSample &s, double delay, double loss);
};
