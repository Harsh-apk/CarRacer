#pragma once

#include "types.hpp"
#import <Cocoa/Cocoa.h>
#include <functional>

namespace apex {

struct HudCallbacks {
    std::function<void(int)> onSelectTrack;
    std::function<void(int)> onSelectCar;
    std::function<void(int)> onSelectLaps;
    std::function<void()> onStartRace;
    std::function<void()> onRestartRace;
    std::function<void()> onNextTrack;
    std::function<void()> onResume;
    std::function<void()> onReturnMenu;
    std::function<void()> onToggleMute;
    std::function<void()> onCycleCamera;
};

} // namespace apex

@interface HudOverlayView : NSView
- (void)setCallbacks:(apex::HudCallbacks)callbacks;
- (void)updateSnapshot:(const apex::HudSnapshot&)snapshot;
@end
