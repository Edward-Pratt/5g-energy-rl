//
// GymReward.cc: moved unchanged from GymConnection::handleMessage.
// Thresholds follow ITU-T G.131: delay <150 ms ideal, <400 ms acceptable;
// loss <1 % excellent, <3 % acceptable; jitter <5 ms excellent.
//

#include "GymReward.h"

double qosScore(double delay, double loss, double jitter)
{
    double delay_reward;
    if      (delay < 0.05)  delay_reward =  1.0;
    else if (delay < 0.15)  delay_reward =  0.5;
    else if (delay < 0.30)  delay_reward =  0.0;
    else if (delay < 0.50)  delay_reward = -1.0 * (delay - 0.30);
    else                    delay_reward = -1.0 - 2.0 * (delay - 0.50);

    double loss_reward;
    if      (loss < 0.01)   loss_reward =  0.5;
    else if (loss < 0.03)   loss_reward =  0.25;
    else if (loss < 0.10)   loss_reward =  0.0;
    else if (loss < 0.30)   loss_reward = -0.5 * loss;
    else                    loss_reward = -2.0;

    double jitter_reward;
    if      (jitter < 0.005) jitter_reward =  0.25;
    else if (jitter < 0.020) jitter_reward =  0.10;
    else if (jitter < 0.050) jitter_reward =  0.0;
    else                     jitter_reward = -0.5 * (jitter - 0.050);

    return delay_reward + loss_reward + jitter_reward;
}

double gymReward(const RewardInputs &in, int version)
{
    double energy_penalty = in.energyJ / 10.0;
    double qos_score = qosScore(in.delay, in.loss, in.jitter);
    double reward = (qos_score < -1.0) ? qos_score - 1.0     // QoS catastrophic: ignore energy
                                       : qos_score - energy_penalty;

    if (version >= 2) {
        if (in.outage) reward -= 1.0;
        return reward;
    }
    // Version 1: a 1 s grace window around the 20 s and 40 s phase changes.
    auto inTrafficGap = [](double t) {
        return (t > 19.5 && t < 20.5) || (t > 39.5 && t < 40.5);
    };
    if (in.simTime > 0.5 && !inTrafficGap(in.simTime) && in.thr < 1e-6)
        reward -= 1.0;
    return reward;
}
