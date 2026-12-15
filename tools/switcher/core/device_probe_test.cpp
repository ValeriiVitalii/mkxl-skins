#include "device_probe.h"

#include "doctest/doctest.h"

TEST_CASE("device_probe: probes once at start, then never on its own") {
    DeviceProbe p;
    CHECK(p.due(0));
    CHECK_FALSE(p.due(16));
    CHECK_FALSE(p.due(600000));
}

TEST_CASE("device_probe: a device change is probed once it settles") {
    DeviceProbe p;
    p.due(0);
    p.device_changed(1000);
    CHECK_FALSE(p.due(1016));
    CHECK_FALSE(p.due(1000 + DeviceProbe::kSettleMs - 1));
    CHECK(p.due(1000 + DeviceProbe::kSettleMs));
    CHECK_FALSE(p.due(1000 + DeviceProbe::kSettleMs + 16));
}

TEST_CASE("device_probe: a burst of changes is probed once, after the last one") {
    DeviceProbe p;
    p.due(0);
    p.device_changed(1000);
    p.device_changed(1500);
    p.device_changed(2000);
    CHECK_FALSE(p.due(1000 + DeviceProbe::kSettleMs));
    CHECK(p.due(2000 + DeviceProbe::kSettleMs));
    CHECK_FALSE(p.due(2000 + DeviceProbe::kSettleMs + 16));
}

TEST_CASE("device_probe: changes that never stop do not hold the probe off") {
    DeviceProbe p;
    p.due(0);
    int probes = 0;
    for (uint64_t t = 1000; t <= 1000 + DeviceProbe::kMaxWaitMs; t += 500) {
        p.device_changed(t);
        if (p.due(t)) ++probes;
    }
    CHECK(probes == 1);
}

TEST_CASE("device_probe: a change before the first frame still gets the start probe") {
    DeviceProbe p;
    p.device_changed(0);
    CHECK(p.due(5));
}
