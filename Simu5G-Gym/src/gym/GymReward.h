#pragma once
//
// GymReward: the dissertation's tiered QoS-minus-energy reward.
//
// Version 1 is the reward as trained in the dissertation: the zero-throughput
// penalty skips hard-coded windows around 20 s and 40 s.
// Version 2 takes the version 2 measurements (frame-id loss, outage delay) and
// applies the zero-throughput penalty whenever traffic was offered and nothing
// arrived, instead of using time windows.
//

struct RewardInputs {
    double thr;          // bps
    double delay;        // s
    double jitter;       // s
    double loss;         // fraction
    double energyJ;      // energy of the tick
    double simTime;      // s
    bool outage;         // version 2 only: traffic offered, nothing delivered
};

double qosScore(double delay, double loss, double jitter);
double gymReward(const RewardInputs &in, int version);
