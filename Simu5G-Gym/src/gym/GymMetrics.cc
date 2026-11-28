//
// GymMetrics.cc: signal subscription and per-tick traffic and SINR measurements.
// The version 1 arithmetic is moved unchanged from GymConnection.cc, so a
// metricsVersion = 1 run reproduces the dissertation's logs bit for bit.
//

#include "GymMetrics.h"

#include "simu5g/apps/cbr/CbrPacket_m.h"
#include "simu5g/stack/phy/LtePhyUe.h"
#include "simu5g/stack/phy/channelmodel/LteChannelModel.h"
#include "inet/common/packet/Packet.h"
#include "inet/transportlayer/common/L4PortTag_m.h"

#include <algorithm>
#include <cmath>
#include <functional>
#include <vector>

using namespace omnetpp;

static double avgMap(const std::unordered_map<const cComponent *, double> &m)
{
    if (m.empty()) return 0.0;
    double s = 0.0;
    for (const auto &kv : m) s += kv.second;
    return s / static_cast<double>(m.size());
}

static double sumMap(const std::unordered_map<const cComponent *, double> &m)
{
    double s = 0.0;
    for (const auto &kv : m) s += kv.second;
    return s;
}

// ── Subscription ──────────────────────────────────────────────────────────────

int GymMetrics::subscribe(cModule *top, const char *sinrDlPath, const char *sinrUlPath)
{
    signals.throughput     = cComponent::registerSignal("voipReceivedThroughput");
    signals.frameDelay     = cComponent::registerSignal("voipFrameDelay");
    signals.jitter         = cComponent::registerSignal("voipJitter");
    signals.loss           = cComponent::registerSignal("voipFrameLoss");
    signals.cbrRxBytes     = cComponent::registerSignal("cbrReceivedBytes");
    signals.cbrTxBytes     = cComponent::registerSignal("cbrGeneratedBytes");
    signals.cbrDelay       = cComponent::registerSignal("cbrFrameDelay");
    signals.genThroughput  = cComponent::registerSignal("voipGeneratedThroughput");
    signals.sinrDl         = cComponent::registerSignal("rcvdSinrDl");
    signals.sinrUl         = cComponent::registerSignal("rcvdSinrUl");
    signals.measuredSinrDl = cComponent::registerSignal("measuredSinrDl");
    signals.measuredSinrUl = cComponent::registerSignal("measuredSinrUl");
    signals.udpToApp       = cComponent::registerSignal("packetSentToUpper");

    int count = 0;
    subscribeApps(top, count);
    subscribeSinr(top, sinrDlPath, sinrUlPath);
    return count;
}

void GymMetrics::subscribeApps(cModule *top, int &count)
{
    auto subscribeApp = [&](cModule *app) {
        for (auto id : {signals.throughput, signals.frameDelay, signals.jitter, signals.loss,
                        signals.cbrRxBytes, signals.cbrTxBytes, signals.cbrDelay, signals.genThroughput})
            app->subscribe(id, this);
        ++count;
    };
    for (int i = 0; auto *ue = top->getSubmodule("ue", i); ++i) {
        for (int j = 0; auto *app = ue->getSubmodule("app", j); ++j)
            subscribeApp(app);
        if (auto *udp = ue->getSubmodule("udp"))
            udp->subscribe(signals.udpToApp, this);
    }
    if (auto *server = top->getSubmodule("server"))
        for (int j = 0; auto *app = server->getSubmodule("app", j); ++j)
            subscribeApp(app);
}

void GymMetrics::subscribeSinr(cModule *top, const char *dlPath, const char *ulPath)
{
    std::vector<cModule *> mods;
    auto add = [&](cModule *m) {
        if (m && std::find(mods.begin(), mods.end(), m) == mods.end()) mods.push_back(m);
    };

    // Prefer the channel model each UE PHY names; fall back to its siblings.
    for (int i = 0; auto *ue = top->getSubmodule("ue", i); ++i) {
        for (const char *rel : {"cellularNic.phy", "cellularNic.nrPhy"}) {
            auto *phy = dynamic_cast<simu5g::LtePhyUe *>(ue->findModuleByPath(rel));
            if (!phy) continue;
            const char *cmPath = phy->par("channelModelModule").stringValue();
            if (cmPath && *cmPath)
                if (auto *cm = phy->findModuleByPath(cmPath)) { add(cm); continue; }
            add(ue->findModuleByPath("cellularNic.nrChannelModel[0]"));
            add(ue->findModuleByPath("cellularNic.channelModel[0]"));
        }
    }
    if (mods.empty()) {
        if (dlPath && *dlPath) add(top->findModuleByPath(dlPath));
        if (ulPath && *ulPath) add(top->findModuleByPath(ulPath));
    }
    if (mods.empty()) {
        std::function<void(cModule *)> walk = [&](cModule *mod) {
            for (cModule::SubmoduleIterator it(mod); !it.end(); ++it) {
                if (dynamic_cast<simu5g::LteChannelModel *>(*it)) add(*it);
                walk(*it);
            }
        };
        walk(top);
    }
    for (auto *m : mods)
        for (auto id : {signals.sinrDl, signals.sinrUl, signals.measuredSinrDl, signals.measuredSinrUl})
            m->subscribe(id, this);
    if (mods.empty())
        EV_WARN << "No SINR channel model modules found. SINR observations will be 0.\n";
}

// ── Signals ───────────────────────────────────────────────────────────────────

void GymMetrics::receiveSignal(cComponent *src, simsignal_t id, double v, cObject *)
{
    if      (id == signals.genThroughput) {}   // read but never used, as before
    else if (id == signals.throughput)    rxThrByComp[src]  = v;
    else if (id == signals.loss)          lossByComp[src]   = v;
    else if (id == signals.frameDelay)    delayByComp[src]  = v;
    else if (id == signals.jitter)        jitterByComp[src] = v;
    else if (id == signals.sinrDl || id == signals.sinrUl ||
             id == signals.measuredSinrDl || id == signals.measuredSinrUl) {
        sinrByComp[src] = v;
        if (id == signals.sinrDl || id == signals.measuredSinrDl)
            sinrDlByComp[src] = v;
    }
}

void GymMetrics::addRxBytes(const cComponent *src, simsignal_t id, double v)
{
    if (id == signals.cbrRxBytes) rxBytesTotal += v;
    else if (id == signals.cbrTxBytes) {
        txBytesTotal += v;
        offeredBytes += v;
        flows.onSent(src, simTime());   // one cbrGeneratedBytes emit per frame
    }
}

void GymMetrics::receiveSignal(cComponent *src, simsignal_t id, intval_t v, cObject *)
{
    addRxBytes(src, id, static_cast<double>(v));
}

void GymMetrics::receiveSignal(cComponent *src, simsignal_t id, uintval_t v, cObject *)
{
    addRxBytes(src, id, static_cast<double>(v));
}

void GymMetrics::receiveSignal(cComponent *, simsignal_t id, const SimTime &v, cObject *)
{
    if (id == signals.cbrDelay) {
        double d = v.dbl();
        delaySum   += d;
        delaySqSum += d * d;
        ++delayCount;
    }
}

void GymMetrics::receiveSignal(cComponent *src, simsignal_t id, cObject *obj, cObject *)
{
    if (id == signals.udpToApp) onDelivered(src, obj);
}

void GymMetrics::onDelivered(const cComponent *udp, cObject *obj)
{
    auto *pkt = dynamic_cast<inet::Packet *>(obj);
    if (!pkt) return;
    auto cbr = pkt->peekAtFront<simu5g::CbrPacket>(inet::b(-1), inet::Chunk::PF_ALLOW_NULLPTR);
    if (!cbr) return;
    auto ports = pkt->findTag<inet::L4PortInd>();
    flows.onDelivered(udp, ports ? ports->getSrcPort() : -1, cbr->getFrameId(), simTime());
}

// ── Tick ──────────────────────────────────────────────────────────────────────

TickSample GymMetrics::take(double dt, simtime_t now, double deadline)
{
    TickSample s;

    const double rxBytesDelta = rxBytesTotal - lastRxBytesTotal;
    const double txBytesDelta = txBytesTotal - lastTxBytesTotal;
    const bool hasCbr = (rxBytesDelta > 0.0) || (txBytesDelta > 0.0) || (delayCount > 0);

    double thr_cbr = 0.0, delay_cbr = 0.0, jitter_cbr = 0.0, loss_cbr = 0.0;
    if (hasCbr) {
        double rxDelta = std::max(0.0, rxBytesDelta);
        double txDelta = std::max(0.0, txBytesDelta);
        thr_cbr = (dt > 0.0) ? (rxDelta * 8.0 / dt) : 0.0;
        if (delayCount > 0) {
            delay_cbr     = delaySum / delayCount;
            double meanSq = delaySqSum / delayCount;
            jitter_cbr    = std::sqrt(std::max(0.0, meanSq - delay_cbr * delay_cbr));
        }
        if (txDelta > 0.0)
            loss_cbr = std::max(0.0, std::min(1.0, 1.0 - rxDelta / txDelta));
        lastRxBytesTotal = rxBytesTotal;
        lastTxBytesTotal = txBytesTotal;
        delaySum = delaySqSum = 0.0;
        delayCount = 0;
    }

    double thr_voip    = sumMap(rxThrByComp) * 8.0;
    double delay_voip  = avgMap(delayByComp);
    double jitter_voip = avgMap(jitterByComp);
    double loss_voip   = avgMap(lossByComp);

    s.thr    = thr_cbr + thr_voip;
    s.delay  = (delay_cbr > 0.0 && delay_voip > 0.0) ? (delay_cbr + delay_voip) / 2.0
                                                     : std::max(delay_cbr, delay_voip);
    s.jitter = (jitter_cbr > 0.0 && jitter_voip > 0.0) ? (jitter_cbr + jitter_voip) / 2.0
                                                       : std::max(jitter_cbr, jitter_voip);
    s.loss   = (loss_cbr > 0.0 && loss_voip > 0.0) ? (loss_cbr + loss_voip) / 2.0
                                                   : std::max(loss_cbr, loss_voip);

    const bool sinrEmpty = sinrByComp.empty();
    s.sinr = avgMap(sinrByComp);
    if (!warnedNoSinr && sinrEmpty && now > 0.5) {
        EV_WARN << "No SINR samples received. Check channel model paths and collectSinrStatistics.\n";
        warnedNoSinr = true;
    }

    // Version 2.
    s.offeredBps = (dt > 0.0) ? offeredBytes * 8.0 / dt : 0.0;
    const FlowTick ft = flows.take(now, deadline, dt);
    s.outage = ft.outage;
    s.lossFid = ft.resolved > 0 ? static_cast<double>(ft.lost) / static_cast<double>(ft.resolved) : 0.0;
    s.delayOutage = ft.outage ? std::max(s.delay, ft.outageAge) : s.delay;
    if (!sinrDlByComp.empty()) lastSinrDl = avgMap(sinrDlByComp);
    s.sinrDl = lastSinrDl;

    rxThrByComp.clear();
    delayByComp.clear();
    jitterByComp.clear();
    lossByComp.clear();
    sinrByComp.clear();
    sinrDlByComp.clear();
    offeredBytes = 0.0;
    return s;
}
