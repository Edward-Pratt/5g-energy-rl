//
// GymConnection.cc: the gym environment's lifecycle, tick, action and ZMQ link.
// Measurements live in GymMetrics, the reward in GymReward.
//

#include "GymConnection.h"
#include "GymEnergyConsumer.h"
#include "GymReward.h"
#include "simu5g/stack/phy/LtePhyEnb.h"
#include <cmath>
#include <algorithm>

Define_Module(GymConnection);

static double safe(double x)
{
    return std::isfinite(x) ? x : 0.0;
}

// ── initialize ────────────────────────────────────────────────────────────────

void GymConnection::initialize()
{
    std::string host = par("host").stdstringValue();
    int         port = par("port").intValue();

    if (host.empty()) {
        const char *env = std::getenv("VEINS_GYM_HOST");
        if (env) host = env;
        else throw omnetpp::cRuntimeError("Gym host not configured!");
    }
    if (port < 0) {
        const char *env = std::getenv("VEINS_GYM_PORT");
        if (env) port = std::atoi(env);
        else throw omnetpp::cRuntimeError("Gym port not configured!");
    }
    metricsVersion = par("metricsVersion").intValue();
    if (metricsVersion < 1 || metricsVersion > 2)
        throw omnetpp::cRuntimeError("metricsVersion must be 1 or 2, got %d", metricsVersion);

    EV_INFO << "Connecting to tcp://" << host << ":" << port << "\n";
    socket.connect("tcp://" + host + ":" + std::to_string(port));

    veinsgym::proto::Request init_request;
    *(init_request.mutable_init()->mutable_observation_space_code()) =
        par("observation_space").stdstringValue();
    *(init_request.mutable_init()->mutable_action_space_code()) =
        par("action_space").stdstringValue();
    communicate(init_request);

    int apps = metrics.subscribe(getSystemModule(), par("sinrDlPath").stringValue(),
                                 par("sinrUlPath").stringValue());
    if (apps == 0)
        EV_WARN << "No app modules found to subscribe. All traffic metrics will be 0.\n";

    const char *gnbPhyPath = par("gnbPhyPath").stringValue();
    gnbPhy = dynamic_cast<simu5g::LtePhyEnb *>(findModuleByPath(gnbPhyPath));
    if (!gnbPhy)
        EV_WARN << "gNB PHY not found at '" << gnbPhyPath << "'. TX power will not be controlled.\n";

    const char *ecPath = par("energyConsumerPath").stringValue();
    energyConsumer = dynamic_cast<GymEnergyConsumer *>(findModuleByPath(ecPath));
    if (!energyConsumer)
        EV_WARN << "Energy consumer not found at '" << ecPath << "'.\n";

    // Read the energy parameters now, so a missing one fails at startup.
    (void)par("pActive").doubleValue();
    (void)par("pSleep").doubleValue();
    (void)par("pComputeBase").doubleValue();
    (void)par("pComputePerUe").doubleValue();
    (void)par("pTxCoeff").doubleValue();

    stepEnergyJ    = 0.0;
    deliveredBits  = 0.0;
    stepId = 1;

    currentTxPowerDbm = par("txPowerMax").doubleValue();
    applyMultiplier(mAction);

    tick = new omnetpp::cMessage("gymTick");
    scheduleAt(omnetpp::simTime(), tick);
}

// ── Energy ────────────────────────────────────────────────────────────────────

void GymConnection::updateEnergy()
{
    stepEnergyJ = 0.0;

    auto now = omnetpp::simTime();
    double dt = (now - lastEnergyT).dbl();
    if (dt <= 0.0) return;

    // Parameters are validated once in initialize(); reads here are safe.
    double pActive      = par("pActive").doubleValue();
    double pSleep       = par("pSleep").doubleValue();
    double pComputeBase = par("pComputeBase").doubleValue();
    double pComputePerUe = par("pComputePerUe").doubleValue();
    double pTxCoeff     = par("pTxCoeff").doubleValue();

    double alpha    = std::max(0.0, std::min(2.0, mAction)) / 2.0;
    double pBase    = pSleep + alpha * (pActive - pSleep);
    double pCompute = pComputeBase + pComputePerUe * getNumUE() * alpha;
    double txMw     = std::pow(10.0, currentTxPowerDbm / 10.0);
    double pTx      = pTxCoeff * txMw;
    double p        = pBase + pCompute + pTx;

    if (energyConsumer)
        energyConsumer->setPowerConsumptionW(p);

    stepEnergyJ = p * dt;
    energyJ    += stepEnergyJ;
    lastEnergyT = now;
}

// FIX #10: warn explicitly if numUe is missing.
int GymConnection::getNumUE() const
{
    auto *top = getSystemModule();
    if (top->hasPar("numUe"))
        return top->par("numUe").intValue();
    EV_WARN << "numUe parameter not found on network; energy computation may be wrong.\n";
    return 0;
}

// ── handleMessage ─────────────────────────────────────────────────────────────

void GymConnection::handleMessage(omnetpp::cMessage *msg)
{
    if (msg != tick) return;

    updateEnergy();

    const double dt = par("tickInterval").doubleValue();
    const TickSample s = metrics.take(dt, omnetpp::simTime(), par("lossDeadline").doubleValue());
    const bool v2 = metricsVersion >= 2;
    const double delay = v2 ? s.delayOutage : s.delay;
    const double loss  = v2 ? s.lossFid     : s.loss;
    const double E     = stepEnergyJ;

    deliveredBits += std::max(0.0, s.thr) * dt;

    RewardInputs in{s.thr, delay, s.jitter, loss, E, omnetpp::simTime().dbl(), s.outage};
    const double reward = gymReward(in, metricsVersion);

    veinsgym::proto::Request req;
    req.set_id(stepId++);
    auto *step = req.mutable_step();
    addObservation(step->mutable_observation()->mutable_box(), s, delay, loss);
    step->mutable_reward()->mutable_box()->add_values(reward);

    auto reply = communicate(req);

    if (reply.payload_case() == veinsgym::proto::Reply::kAction) {
        const auto &actSpace = reply.action();
        if (actSpace.value_case() == veinsgym::proto::Space::kBox) {
            double m = actSpace.box().values_size() > 0 ? actSpace.box().values(0) : 0.0;
            EV_INFO << "Gym Box action: " << m << "\n";
            applyMultiplier(m);
        }
        else if (actSpace.value_case() == veinsgym::proto::Space::kDiscrete) {
            int a = static_cast<int>(actSpace.discrete().value());
            EV_INFO << "Gym Discrete action: " << a << "\n";
            applyAction(a);
            double m = (a == 0) ? 2.0 : (a == 1) ? 1.0 : 0.0;
            applyMultiplier(m);
        }
    }

    scheduleAt(omnetpp::simTime() + par("tickInterval"), tick);
}

// Version 1: thr, delay, jitter, loss, numUe, step energy, TX power, SINR.
// Version 2: the same eight, measured as in GymMetrics.h, then offered load in bps.
void GymConnection::addObservation(veinsgym::proto::Box *box, const TickSample &s,
                                   double delay, double loss)
{
    box->add_values(safe(s.thr));
    box->add_values(safe(delay));
    box->add_values(safe(s.jitter));
    box->add_values(safe(loss));
    box->add_values(safe(static_cast<double>(getNumUE())));
    box->add_values(safe(stepEnergyJ));
    box->add_values(safe(currentTxPowerDbm));
    box->add_values(safe(metricsVersion >= 2 ? s.sinrDl : s.sinr));
    if (metricsVersion >= 2)
        box->add_values(safe(s.offeredBps));
}

// ── applyMultiplier ───────────────────────────────────────────────────────────
//
// Only the gNB (base station) TX power is adjusted by the RL agent.
// UE TX power is set statically by omnetpp.ini (**.ueTxPower = 26dBm) and
// is never touched here — controlling it is outside the project scope.

void GymConnection::applyMultiplier(double m)
{
    mAction = std::max(0.0, std::min(2.0, m));
    double alpha = mAction / 2.0;

    double txMin = par("txPowerMin").doubleValue();
    double txMax = par("txPowerMax").doubleValue();
    currentTxPowerDbm = txMin + alpha * (txMax - txMin);

    if (gnbPhy)
        gnbPhy->setTxPowerDbm(currentTxPowerDbm);
    // UE PHYs are intentionally not modified.
}

// ── applyAction ───────────────────────────────────────────────────────────────
//
// FIX #1: the new multi-phase / multi-UE scenarios have up to numUe*3 server
// apps.  Control ALL of them, not just app[0].

void GymConnection::applyAction(int a)
{
    auto *top    = getSystemModule();
    auto *server = top->getSubmodule("server");
    if (!server) {
        EV_WARN << "No server module found for traffic control.\n";
        return;
    }

    for (int j = 0; ; ++j) {
        auto *app = server->getSubmodule("app", j);
        if (!app) break;

        if (!app->hasPar("gymPaused") || !app->hasPar("samplingTime")) {
            EV_WARN << "server.app[" << j << "] missing gymPaused / samplingTime parameter; skipping.\n";
            continue;
        }

        if (a == 0) {                           // ACTIVE – full rate
            app->par("gymPaused").setBoolValue(false);
            app->par("samplingTime").setDoubleValue(0.02);
        } else if (a == 1) {                    // REDUCED – half rate
            app->par("gymPaused").setBoolValue(false);
            app->par("samplingTime").setDoubleValue(0.04);
        } else {                                // PAUSED
            app->par("gymPaused").setBoolValue(true);
        }
    }
}

// ── communicate ───────────────────────────────────────────────────────────────

veinsgym::proto::Reply GymConnection::communicate(const veinsgym::proto::Request &request)
{
    std::string msg = request.SerializeAsString();
    socket.send(zmq::message_t(msg.data(), msg.size()), zmq::send_flags::none);

    zmq::message_t response_msg;
    auto result = socket.recv(response_msg, zmq::recv_flags::none);
    if (!result) {
        EV_WARN << "ZMQ recv failed.\n";
        return veinsgym::proto::Reply();
    }

    veinsgym::proto::Reply reply;
    reply.ParseFromString(std::string(
        static_cast<char *>(response_msg.data()), response_msg.size()));
    return reply;
}

// ── Destructor / finish ───────────────────────────────────────────────────────

void GymConnection::sendShutdown()
{
    if (shutdownSent) return;
    veinsgym::proto::Request req;
    *(req.mutable_shutdown()) = {};
    communicate(req);
    shutdownSent = true;
}

GymConnection::~GymConnection()
{
    if (tick) {
        cancelAndDelete(tick);
        tick = nullptr;
    }
    sendShutdown();
}

void GymConnection::finish()
{
    sendShutdown();
}
