#include "hud_view.hpp"
#include "track.hpp"
#include <cmath>
#include <cstdio>
#include <vector>

namespace {

struct HitBox {
    NSRect rect;
    std::function<void()> action;
};

NSString* fmtTime(float sec) {
    if (sec <= 0.0f) return @"--:--.--";
    int mins = static_cast<int>(sec) / 60;
    float rem = sec - mins * 60;
    return [NSString stringWithFormat:@"%02d:%05.2f", mins, rem];
}

NSString* ordinalSuffix(int pos) {
    if (pos == 1) return @"ST";
    if (pos == 2) return @"ND";
    if (pos == 3) return @"RD";
    return @"TH";
}

void drawGlassRect(NSRect r, CGFloat radius, NSColor* fill, NSColor* border, CGFloat borderWidth = 1.0) {
    NSBezierPath* path = [NSBezierPath bezierPathWithRoundedRect:r xRadius:radius yRadius:radius];
    [fill setFill];
    [path fill];
    if (border) {
        [border setStroke];
        path.lineWidth = borderWidth;
        [path stroke];
    }
}

void drawText(NSString* str, NSRect rect, NSFont* font, NSColor* color, NSTextAlignment align = NSTextAlignmentLeft) {
    NSMutableParagraphStyle* ps = [[NSMutableParagraphStyle alloc] init];
    ps.alignment = align;
    NSDictionary* attrs = @{
        NSFontAttributeName: font,
        NSForegroundColorAttributeName: color,
        NSParagraphStyleAttributeName: ps
    };
    [str drawInRect:rect withAttributes:attrs];
}

NSFont* uiFont(CGFloat size, NSFontWeight weight) {
    return [NSFont systemFontOfSize:size weight:weight];
}

NSFont* monoFont(CGFloat size, NSFontWeight weight) {
    return [NSFont monospacedDigitSystemFontOfSize:size weight:weight];
}

} // namespace

@interface HudOverlayView () {
    apex::HudSnapshot _snap;
    apex::HudCallbacks _cb;
    std::vector<HitBox> _hitBoxes;
    NSPoint _hoverPt;
}
@end

@implementation HudOverlayView

- (instancetype)initWithFrame:(NSRect)frameRect {
    self = [super initWithFrame:frameRect];
    if (self) {
        self.wantsLayer = YES;
        self.layer.opaque = NO;
        _hoverPt = NSMakePoint(-1000, -1000);
        NSTrackingArea* area = [[NSTrackingArea alloc] initWithRect:self.bounds
                                                            options:(NSTrackingMouseMoved | NSTrackingActiveAlways | NSTrackingInVisibleRect)
                                                              owner:self
                                                           userInfo:nil];
        [self addTrackingArea:area];
    }
    return self;
}

- (BOOL)isOpaque { return NO; }
- (BOOL)isFlipped { return NO; }

- (void)setCallbacks:(apex::HudCallbacks)callbacks {
    _cb = std::move(callbacks);
}

- (void)updateSnapshot:(const apex::HudSnapshot&)snapshot {
    _snap = snapshot;
    [self setNeedsDisplay:YES];
}

- (void)mouseMoved:(NSEvent*)event {
    _hoverPt = [self convertPoint:event.locationInWindow fromView:nil];
}

- (void)mouseDown:(NSEvent*)event {
    NSPoint pt = [self convertPoint:event.locationInWindow fromView:nil];
    for (const auto& hb : _hitBoxes) {
        if (NSPointInRect(pt, hb.rect)) {
            if (hb.action) hb.action();
            return;
        }
    }
    [super mouseDown:event];
}

- (BOOL)isHovered:(NSRect)r {
    return NSPointInRect(_hoverPt, r);
}

- (void)drawRect:(NSRect)dirtyRect {
    _hitBoxes.clear();
    const NSRect b = self.bounds;
    const CGFloat W = b.size.width;
    const CGFloat H = b.size.height;

    if (_snap.phase == apex::GamePhase::Menu) {
        [self drawMenuWithW:W H:H];
        return;
    }

    // Active race / countdown / pause / finished HUD underneath overlays
    [self drawRaceHudWithW:W H:H];

    if (_snap.phase == apex::GamePhase::Paused) {
        [self drawPauseOverlayWithW:W H:H];
    } else if (_snap.phase == apex::GamePhase::Finished) {
        [self drawFinishOverlayWithW:W H:H];
    }
}

- (void)drawButton:(NSRect)r title:(NSString*)title primary:(BOOL)primary active:(BOOL)active action:(std::function<void()>)action {
    BOOL hov = [self isHovered:r];
    NSColor* fill;
    NSColor* border;
    NSColor* textCol = [NSColor whiteColor];

    if (primary) {
        fill = hov ? [NSColor colorWithCalibratedRed:1.0 green:0.32 blue:0.18 alpha:0.98]
                   : [NSColor colorWithCalibratedRed:0.95 green:0.22 blue:0.16 alpha:0.94];
        border = [NSColor colorWithCalibratedRed:1.0 green:0.65 blue:0.45 alpha:0.9];
    } else if (active) {
        fill = [NSColor colorWithCalibratedRed:0.12 green:0.68 blue:0.95 alpha:0.34];
        border = [NSColor colorWithCalibratedRed:0.28 green:0.86 blue:1.0 alpha:0.95];
    } else {
        fill = hov ? [NSColor colorWithCalibratedWhite:1.0 alpha:0.18]
                   : [NSColor colorWithCalibratedWhite:0.06 alpha:0.62];
        border = [NSColor colorWithCalibratedWhite:1.0 alpha:(hov ? 0.45 : 0.18)];
    }

    drawGlassRect(r, 10.0, fill, border, primary || active ? 1.8 : 1.0);
    CGFloat fSize = primary ? 20.0 : 13.0;
    NSRect tr = NSMakeRect(r.origin.x, r.origin.y + (r.size.height - fSize - 4) * 0.5, r.size.width, fSize + 6);
    drawText(title, tr, uiFont(fSize, primary ? NSFontWeightBlack : NSFontWeightBold), textCol, NSTextAlignmentCenter);
    _hitBoxes.push_back({r, std::move(action)});
}

- (void)drawMenuWithW:(CGFloat)W H:(CGFloat)H {
    // Subtle bottom-to-top dark gradient vignette so live 3D attract race stays bright and legible
    NSGradient* grad = [[NSGradient alloc] initWithColorsAndLocations:
                        [NSColor colorWithCalibratedRed:0.03 green:0.04 blue:0.08 alpha:0.84], 0.0,
                        [NSColor colorWithCalibratedRed:0.03 green:0.04 blue:0.08 alpha:0.35], 0.44,
                        [NSColor colorWithCalibratedRed:0.03 green:0.04 blue:0.08 alpha:0.05], 0.78,
                        [NSColor colorWithCalibratedRed:0.03 green:0.04 blue:0.08 alpha:0.35], 1.0,
                        nil];
    [grad drawInRect:self.bounds angle:90.0];

    // Title block (top-left, crisp motorsport style)
    drawText(@"APEX RUSH", NSMakeRect(42, H - 106, 520, 68),
             uiFont(56, NSFontWeightBlack), [NSColor whiteColor], NSTextAlignmentLeft);
    drawText(@"NATIVE METAL  •  APPLE SILICON  •  COREAUDIO", NSMakeRect(45, H - 126, 480, 24),
             uiFont(12, NSFontWeightBold), [NSColor colorWithCalibratedRed:0.45 green:0.85 blue:1.0 alpha:0.92], NSTextAlignmentLeft);

    // Compact bottom-anchored control dock so 70% of the screen shows the live 3D cars racing!
    CGFloat panelW = std::min<CGFloat>(W - 64.0, 920.0);
    CGFloat panelH = 198.0;
    CGFloat px = (W - panelW) * 0.5;
    CGFloat py = 28.0;
    drawGlassRect(NSMakeRect(px, py, panelW, panelH), 16.0,
                  [NSColor colorWithCalibratedRed:0.05 green:0.07 blue:0.12 alpha:0.78],
                  [NSColor colorWithCalibratedWhite:1.0 alpha:0.18], 1.2);

    // Row 1: Track selector
    CGFloat innerX = px + 22;
    CGFloat trackW = (panelW - 44 - 24) / 3.0;
    drawText(@"CIRCUIT", NSMakeRect(innerX, py + panelH - 30, 140, 18),
             uiFont(11, NSFontWeightHeavy), [NSColor colorWithCalibratedWhite:1.0 alpha:0.55]);
    for (int i = 0; i < apex::kNumTracks; ++i) {
        apex::TrackThemeInfo th = apex::getTrackTheme(i);
        NSRect tr = NSMakeRect(innerX + i * (trackW + 12), py + panelH - 80, trackW, 46);
        BOOL sel = (_snap.trackIndex == i);
        BOOL hov = [self isHovered:tr];
        NSColor* fill = sel ? [NSColor colorWithCalibratedRed:0.10 green:0.65 blue:0.95 alpha:0.28]
                            : [NSColor colorWithCalibratedWhite:hov ? 1.0 : 0.0 alpha:hov ? 0.14 : 0.42];
        NSColor* brd = sel ? [NSColor colorWithCalibratedRed:0.32 green:0.88 blue:1.0 alpha:0.95]
                           : [NSColor colorWithCalibratedWhite:1.0 alpha:0.15];
        drawGlassRect(tr, 10.0, fill, brd, sel ? 1.8 : 1.0);
        // Color accent strip
        NSColor* acc = [NSColor colorWithCalibratedRed:th.curbA.x green:th.curbA.y blue:th.curbA.z alpha:0.95];
        drawGlassRect(NSMakeRect(tr.origin.x + 8, tr.origin.y + 8, 4, tr.size.height - 16), 2.0, acc, nil, 0);
        drawText([NSString stringWithUTF8String:th.name],
                 NSMakeRect(tr.origin.x + 19, tr.origin.y + 22, tr.size.width - 24, 18),
                 uiFont(13, NSFontWeightHeavy), [NSColor whiteColor]);
        drawText([NSString stringWithUTF8String:th.subtitle],
                 NSMakeRect(tr.origin.x + 19, tr.origin.y + 6, tr.size.width - 24, 15),
                 uiFont(10, NSFontWeightMedium), [NSColor colorWithCalibratedWhite:1.0 alpha:0.66]);
        int ti = i;
        _hitBoxes.push_back({tr, [self, ti]() { if (_cb.onSelectTrack) _cb.onSelectTrack(ti); }});
    }

    // Row 2: Car selector + Laps + RACE button
    drawText(@"MACHINE", NSMakeRect(innerX, py + 84, 140, 18),
             uiFont(11, NSFontWeightHeavy), [NSColor colorWithCalibratedWhite:1.0 alpha:0.55]);
    CGFloat carsTotalW = panelW - 44 - 335;
    CGFloat carW = (carsTotalW - 24) / 4.0;
    for (int i = 0; i < apex::kNumCarSpecs; ++i) {
        const auto& cs = apex::kCarSpecs[i];
        NSRect cr = NSMakeRect(innerX + i * (carW + 8), py + 24, carW, 56);
        BOOL sel = (_snap.carIndex == i);
        BOOL hov = [self isHovered:cr];
        NSColor* fill = sel ? [NSColor colorWithCalibratedWhite:1.0 alpha:0.18]
                            : [NSColor colorWithCalibratedWhite:hov ? 1.0 : 0.0 alpha:hov ? 0.12 : 0.42];
        NSColor* swatch = [NSColor colorWithCalibratedRed:cs.bodyColor.x green:cs.bodyColor.y blue:cs.bodyColor.z alpha:1.0];
        NSColor* brd = sel ? swatch : [NSColor colorWithCalibratedWhite:1.0 alpha:0.15];
        drawGlassRect(cr, 10.0, fill, brd, sel ? 2.0 : 1.0);
        // Livery dot
        drawGlassRect(NSMakeRect(cr.origin.x + 10, cr.origin.y + 32, 16, 12), 3.0, swatch,
                      [NSColor colorWithCalibratedWhite:1.0 alpha:0.35], 0.8);
        drawText([NSString stringWithUTF8String:cs.badge],
                 NSMakeRect(cr.origin.x + 30, cr.origin.y + 30, cr.size.width - 34, 15),
                 uiFont(9, NSFontWeightBlack), [NSColor colorWithCalibratedWhite:1.0 alpha:0.75]);
        drawText([NSString stringWithUTF8String:cs.name],
                 NSMakeRect(cr.origin.x + 10, cr.origin.y + 9, cr.size.width - 14, 18),
                 uiFont(11.5, NSFontWeightHeavy), [NSColor whiteColor]);
        int ci = i;
        _hitBoxes.push_back({cr, [self, ci]() { if (_cb.onSelectCar) _cb.onSelectCar(ci); }});
    }

    // Lap pills
    CGFloat lapX = innerX + carsTotalW + 18;
    drawText(@"LAPS", NSMakeRect(lapX, py + 84, 80, 18),
             uiFont(11, NSFontWeightHeavy), [NSColor colorWithCalibratedWhite:1.0 alpha:0.55]);
    const int lapOpts[3] = {2, 3, 5};
    for (int i = 0; i < 3; ++i) {
        int lVal = lapOpts[i];
        NSRect lr = NSMakeRect(lapX + i * 44, py + 24, 38, 56);
        [self drawButton:lr
                   title:[NSString stringWithFormat:@"%d", lVal]
                 primary:NO
                  active:(_snap.lapCountTarget == lVal)
                  action:[self, lVal]() { if (_cb.onSelectLaps) _cb.onSelectLaps(lVal); }];
    }

    // Big primary RACE button
    NSRect raceBtn = NSMakeRect(px + panelW - 22 - 165, py + 24, 165, 56);
    [self drawButton:raceBtn title:@"RACE  ▸" primary:YES active:NO action:[self]() {
        if (_cb.onStartRace) _cb.onStartRace();
    }];

    // Top-right best lap record pill for selected track
    NSString* rec = (_snap.recordBestLap > 0.0f)
        ? [NSString stringWithFormat:@"BEST LAP  %@", fmtTime(_snap.recordBestLap)]
        : @"NO LAP RECORD YET";
    NSRect recBox = NSMakeRect(W - 230, H - 62, 194, 32);
    drawGlassRect(recBox, 9.0, [NSColor colorWithCalibratedWhite:0.04 alpha:0.55],
                  [NSColor colorWithCalibratedWhite:1.0 alpha:0.16], 1.0);
    drawText(rec, NSMakeRect(recBox.origin.x + 8, recBox.origin.y + 6, recBox.size.width - 16, 19),
             monoFont(11.5, NSFontWeightBold), [NSColor colorWithCalibratedRed:1.0 green:0.86 blue:0.35 alpha:0.95],
             NSTextAlignmentCenter);
}

- (void)drawRaceHudWithW:(CGFloat)W H:(CGFloat)H {
    // 1. Top-Left: Position & Lap card
    NSRect posCard = NSMakeRect(24, H - 96, 198, 72);
    drawGlassRect(posCard, 12.0, [NSColor colorWithCalibratedRed:0.04 green:0.06 blue:0.10 alpha:0.68],
                  [NSColor colorWithCalibratedWhite:1.0 alpha:0.16], 1.0);
    NSColor* posCol = (_snap.position == 1)
        ? [NSColor colorWithCalibratedRed:1.0 green:0.84 blue:0.22 alpha:1.0]
        : [NSColor whiteColor];
    drawText([NSString stringWithFormat:@"%d", _snap.position],
             NSMakeRect(36, H - 89, 54, 58), uiFont(46, NSFontWeightBlack), posCol, NSTextAlignmentLeft);
    drawText(ordinalSuffix(_snap.position),
             NSMakeRect(76, H - 63, 30, 22), uiFont(13, NSFontWeightHeavy), posCol, NSTextAlignmentLeft);
    drawText([NSString stringWithFormat:@"/ %d", _snap.totalCars],
             NSMakeRect(77, H - 84, 34, 18), uiFont(12, NSFontWeightBold),
             [NSColor colorWithCalibratedWhite:1.0 alpha:0.55], NSTextAlignmentLeft);

    // Divider
    drawGlassRect(NSMakeRect(118, H - 82, 1.5, 44), 0.75, [NSColor colorWithCalibratedWhite:1.0 alpha:0.16], nil, 0);
    drawText(@"LAP", NSMakeRect(130, H - 52, 80, 16), uiFont(10.5, NSFontWeightHeavy),
             [NSColor colorWithCalibratedWhite:1.0 alpha:0.58]);
    drawText([NSString stringWithFormat:@"%d/%d", _snap.lap, _snap.lapCountTarget],
             NSMakeRect(130, H - 84, 84, 32), monoFont(24, NSFontWeightBlack), [NSColor whiteColor]);

    // 2. Top-Center: Timers
    NSRect timeCard = NSMakeRect((W - 266) * 0.5, H - 80, 266, 56);
    drawGlassRect(timeCard, 12.0, [NSColor colorWithCalibratedRed:0.04 green:0.06 blue:0.10 alpha:0.65],
                  [NSColor colorWithCalibratedWhite:1.0 alpha:0.16], 1.0);
    drawText(fmtTime(_snap.raceTime),
             NSMakeRect(timeCard.origin.x, timeCard.origin.y + 22, timeCard.size.width, 28),
             monoFont(22, NSFontWeightBlack), [NSColor whiteColor], NSTextAlignmentCenter);
    NSString* bestStr = [NSString stringWithFormat:@"BEST  %@", fmtTime(_snap.bestLapTime > 0 ? _snap.bestLapTime : _snap.recordBestLap)];
    drawText(bestStr, NSMakeRect(timeCard.origin.x, timeCard.origin.y + 5, timeCard.size.width, 16),
             monoFont(10.5, NSFontWeightBold), [NSColor colorWithCalibratedRed:0.45 green:0.90 blue:1.0 alpha:0.90],
             NSTextAlignmentCenter);

    // 3. Top-Right: 2D Minimap + utility pills
    CGFloat mapSize = 132.0;
    NSRect mapRect = NSMakeRect(W - mapSize - 24, H - mapSize - 24, mapSize, mapSize);
    drawGlassRect(mapRect, 14.0, [NSColor colorWithCalibratedRed:0.04 green:0.06 blue:0.10 alpha:0.64],
                  [NSColor colorWithCalibratedWhite:1.0 alpha:0.18], 1.0);

    if (_snap.minimapTrack.size() >= 3) {
        NSBezierPath* trackPath = [NSBezierPath bezierPath];
        for (size_t i = 0; i < _snap.minimapTrack.size(); ++i) {
            const auto& p = _snap.minimapTrack[i];
            NSPoint np = NSMakePoint(mapRect.origin.x + p.x * mapSize,
                                     mapRect.origin.y + (1.0f - p.y) * mapSize);
            if (i == 0) [trackPath moveToPoint:np];
            else [trackPath lineToPoint:np];
        }
        [trackPath closePath];
        trackPath.lineJoinStyle = NSLineJoinStyleRound;
        [[NSColor colorWithCalibratedWhite:0.0 alpha:0.55] setStroke];
        trackPath.lineWidth = 7.0;
        [trackPath stroke];
        [[NSColor colorWithCalibratedWhite:0.92 alpha:0.78] setStroke];
        trackPath.lineWidth = 3.2;
        [trackPath stroke];

        // Start/finish dot
        const auto& sf = _snap.minimapTrack[0];
        NSRect sfd = NSMakeRect(mapRect.origin.x + sf.x * mapSize - 3.0,
                                mapRect.origin.y + (1.0f - sf.y) * mapSize - 3.0, 6.0, 6.0);
        [[NSColor whiteColor] setFill];
        [[NSBezierPath bezierPathWithOvalInRect:sfd] fill];
    }

    // Draw AI dots first, then player on top with bright halo
    for (int pass = 0; pass < 2; ++pass) {
        for (const auto& d : _snap.minimapCars) {
            if ((pass == 0 && d.isPlayer) || (pass == 1 && !d.isPlayer)) continue;
            CGFloat cx = mapRect.origin.x + d.x * mapSize;
            CGFloat cy = mapRect.origin.y + (1.0f - d.z) * mapSize;
            CGFloat r = d.isPlayer ? 5.5 : 3.8;
            if (d.isPlayer) {
                [[NSColor colorWithCalibratedWhite:1.0 alpha:0.95] setFill];
                [[NSBezierPath bezierPathWithOvalInRect:NSMakeRect(cx - r - 1.8, cy - r - 1.8, (r + 1.8) * 2, (r + 1.8) * 2)] fill];
            }
            [[NSColor colorWithCalibratedRed:d.r green:d.g blue:d.b alpha:1.0] setFill];
            [[NSBezierPath bezierPathWithOvalInRect:NSMakeRect(cx - r, cy - r, r * 2, r * 2)] fill];
        }
    }

    // Compact FPS + Mute pill below minimap
    NSString* utilTxt = [NSString stringWithFormat:@"%d FPS  •  %@",
                         static_cast<int>(_snap.fps + 0.5f), _snap.muted ? @"MUTED" : @"AUDIO"];
    drawText(utilTxt, NSMakeRect(W - mapSize - 24, H - mapSize - 44, mapSize, 16),
             monoFont(10, NSFontWeightBold), [NSColor colorWithCalibratedWhite:1.0 alpha:0.62], NSTextAlignmentCenter);

    // 4. Bottom-Right: Radial Arc Speedometer, Gear, RPM & Nitro Bar
    CGFloat spCx = W - 118.0;
    CGFloat spCy = 98.0;
    CGFloat spR = 72.0;

    // Subtle glass backdrop disc
    NSBezierPath* bgDisc = [NSBezierPath bezierPathWithOvalInRect:NSMakeRect(spCx - 86, spCy - 74, 172, 164)];
    [[NSColor colorWithCalibratedRed:0.04 green:0.06 blue:0.10 alpha:0.64] setFill];
    [bgDisc fill];
    [[NSColor colorWithCalibratedWhite:1.0 alpha:0.15] setStroke];
    bgDisc.lineWidth = 1.0;
    [bgDisc stroke];

    // Background RPM arc (210° sweep from 210° to -30°)
    NSBezierPath* rpmBg = [NSBezierPath bezierPath];
    [rpmBg appendBezierPathWithArcWithCenter:NSMakePoint(spCx, spCy + 8) radius:spR startAngle:215 endAngle:-35 clockwise:YES];
    [[NSColor colorWithCalibratedWhite:1.0 alpha:0.14] setStroke];
    rpmBg.lineWidth = 8.0;
    rpmBg.lineCapStyle = NSLineCapStyleRound;
    [rpmBg stroke];

    // Active RPM arc
    CGFloat endAng = 215.0 - apex::clampf(_snap.rpmNorm, 0.0f, 1.0f) * 250.0;
    NSBezierPath* rpmFg = [NSBezierPath bezierPath];
    [rpmFg appendBezierPathWithArcWithCenter:NSMakePoint(spCx, spCy + 8) radius:spR startAngle:215 endAngle:endAng clockwise:YES];
    NSColor* rpmCol = _snap.boosting
        ? [NSColor colorWithCalibratedRed:0.20 green:0.88 blue:1.0 alpha:1.0]
        : (_snap.rpmNorm > 0.86f
            ? [NSColor colorWithCalibratedRed:1.0 green:0.24 blue:0.18 alpha:1.0]
            : [NSColor colorWithCalibratedRed:1.0 green:0.74 blue:0.18 alpha:1.0]);
    [rpmCol setStroke];
    rpmFg.lineWidth = 8.0;
    rpmFg.lineCapStyle = NSLineCapStyleRound;
    [rpmFg stroke];

    // Digital speed readout
    drawText([NSString stringWithFormat:@"%d", static_cast<int>(_snap.speedKmh + 0.5f)],
             NSMakeRect(spCx - 58, spCy - 8, 116, 46),
             monoFont(38, NSFontWeightBlack),
             _snap.boosting ? [NSColor colorWithCalibratedRed:0.45 green:0.95 blue:1.0 alpha:1.0] : [NSColor whiteColor],
             NSTextAlignmentCenter);
    drawText(@"KM/H", NSMakeRect(spCx - 40, spCy - 22, 80, 16),
             uiFont(10.5, NSFontWeightHeavy), [NSColor colorWithCalibratedWhite:1.0 alpha:0.58], NSTextAlignmentCenter);

    // Gear badge
    NSString* gStr = (_snap.gear == 0) ? @"R" : [NSString stringWithFormat:@"%d", _snap.gear];
    drawGlassRect(NSMakeRect(spCx - 16, spCy + 42, 32, 22), 6.0,
                  [NSColor colorWithCalibratedRed:0.95 green:0.22 blue:0.16 alpha:0.88], nil, 0);
    drawText(gStr, NSMakeRect(spCx - 16, spCy + 43, 32, 19),
             monoFont(14, NSFontWeightBlack), [NSColor whiteColor], NSTextAlignmentCenter);

    // Nitro Boost bar cleanly below dial
    NSRect boostBg = NSMakeRect(spCx - 66, spCy - 52, 132, 12);
    drawGlassRect(boostBg, 6.0, [NSColor colorWithCalibratedWhite:1.0 alpha:0.14],
                  [NSColor colorWithCalibratedWhite:1.0 alpha:0.22], 0.8);
    CGFloat fillW = (boostBg.size.width - 2) * apex::clampf(_snap.boostNorm, 0.0f, 1.0f);
    if (fillW > 2.0) {
        NSColor* bCol = _snap.boosting
            ? [NSColor colorWithCalibratedRed:0.25 green:0.95 blue:1.0 alpha:1.0]
            : [NSColor colorWithCalibratedRed:0.12 green:0.68 blue:0.98 alpha:0.95];
        drawGlassRect(NSMakeRect(boostBg.origin.x + 1, boostBg.origin.y + 1, fillW, boostBg.size.height - 2), 5.0, bCol, nil, 0);
    }
    drawText(_snap.boosting ? @"NITRO ACTIVE" : @"NITRO  [SHIFT]",
             NSMakeRect(spCx - 66, spCy - 68, 132, 14),
             uiFont(9.5, NSFontWeightHeavy),
             _snap.boosting ? [NSColor colorWithCalibratedRed:0.35 green:0.95 blue:1.0 alpha:1.0]
                            : [NSColor colorWithCalibratedWhite:1.0 alpha:0.60],
             NSTextAlignmentCenter);

    // 5. Bottom-Left: Subtle controls pill + Drift score pop
    if (_snap.driftCharge > 0.08f && _snap.phase == apex::GamePhase::Racing) {
        drawGlassRect(NSMakeRect(24, 62, 168, 32), 8.0,
                      [NSColor colorWithCalibratedRed:1.0 green:0.46 blue:0.10 alpha:0.85], nil, 0);
        drawText([NSString stringWithFormat:@"DRIFT  %d", _snap.driftScore],
                 NSMakeRect(24, 67, 168, 22), monoFont(14, NSFontWeightBlack), [NSColor whiteColor], NSTextAlignmentCenter);
    }

    drawGlassRect(NSMakeRect(24, 22, 410, 28), 8.0,
                  [NSColor colorWithCalibratedRed:0.04 green:0.06 blue:0.10 alpha:0.50],
                  [NSColor colorWithCalibratedWhite:1.0 alpha:0.12], 0.8);
    drawText(@"WASD/ARROWS Drive  •  SPACE Drift  •  SHIFT Nitro  •  C Cam  •  M Mute  •  P Pause",
             NSMakeRect(32, 27, 394, 18), uiFont(10.5, NSFontWeightSemibold),
             [NSColor colorWithCalibratedWhite:1.0 alpha:0.68], NSTextAlignmentLeft);

    // 6. Transient center banners (Countdown, GO!, Lap, Wrong Way)
    if (_snap.phase == apex::GamePhase::Countdown && _snap.countdownTimer > 0.0f) {
        int num = static_cast<int>(std::ceil(_snap.countdownTimer));
        if (num >= 1 && num <= 3) {
            drawText([NSString stringWithFormat:@"%d", num],
                     NSMakeRect(0, H * 0.50 - 30, W, 120),
                     uiFont(96, NSFontWeightBlack),
                     [NSColor colorWithCalibratedRed:1.0 green:0.22 blue:0.16 alpha:0.96],
                     NSTextAlignmentCenter);
        }
    } else if (_snap.goBannerTimer > 0.0f) {
        CGFloat a = std::min<CGFloat>(1.0, _snap.goBannerTimer);
        drawText(@"GO!", NSMakeRect(0, H * 0.52 - 20, W, 110),
                 uiFont(84, NSFontWeightBlack),
                 [NSColor colorWithCalibratedRed:0.20 green:1.0 blue:0.44 alpha:a],
                 NSTextAlignmentCenter);
    } else if (_snap.wrongWay) {
        drawGlassRect(NSMakeRect((W - 260) * 0.5, H * 0.65, 260, 48), 10.0,
                      [NSColor colorWithCalibratedRed:0.90 green:0.12 blue:0.12 alpha:0.88], nil, 0);
        drawText(@"WRONG WAY", NSMakeRect((W - 260) * 0.5, H * 0.65 + 9, 260, 30),
                 uiFont(24, NSFontWeightBlack), [NSColor whiteColor], NSTextAlignmentCenter);
    } else if (_snap.lapBannerTimer > 0.0f && _snap.lapBannerText[0] != '\0') {
        CGFloat a = std::min<CGFloat>(1.0, _snap.lapBannerTimer);
        drawText([NSString stringWithUTF8String:_snap.lapBannerText],
                 NSMakeRect(0, H * 0.64, W, 56),
                 uiFont(42, NSFontWeightBlack),
                 [NSColor colorWithCalibratedRed:1.0 green:0.86 blue:0.28 alpha:a],
                 NSTextAlignmentCenter);
    }
}

- (void)drawPauseOverlayWithW:(CGFloat)W H:(CGFloat)H {
    [[NSColor colorWithCalibratedRed:0.02 green:0.03 blue:0.06 alpha:0.62] setFill];
    NSRectFillUsingOperation(self.bounds, NSCompositingOperationSourceOver);

    CGFloat pw = 340, ph = 290;
    CGFloat px = (W - pw) * 0.5, py = (H - ph) * 0.5;
    drawGlassRect(NSMakeRect(px, py, pw, ph), 18.0,
                  [NSColor colorWithCalibratedRed:0.06 green:0.08 blue:0.14 alpha:0.88],
                  [NSColor colorWithCalibratedWhite:1.0 alpha:0.20], 1.2);
    drawText(@"PAUSED", NSMakeRect(px, py + ph - 64, pw, 40),
             uiFont(32, NSFontWeightBlack), [NSColor whiteColor], NSTextAlignmentCenter);

    [self drawButton:NSMakeRect(px + 34, py + 158, pw - 68, 46) title:@"RESUME" primary:YES active:NO
              action:[self]() { if (_cb.onResume) _cb.onResume(); }];
    [self drawButton:NSMakeRect(px + 34, py + 98, pw - 68, 44) title:@"RESTART RACE" primary:NO active:NO
              action:[self]() { if (_cb.onRestartRace) _cb.onRestartRace(); }];
    [self drawButton:NSMakeRect(px + 34, py + 38, pw - 68, 44) title:@"MAIN MENU" primary:NO active:NO
              action:[self]() { if (_cb.onReturnMenu) _cb.onReturnMenu(); }];
}

- (void)drawFinishOverlayWithW:(CGFloat)W H:(CGFloat)H {
    [[NSColor colorWithCalibratedRed:0.02 green:0.03 blue:0.06 alpha:0.68] setFill];
    NSRectFillUsingOperation(self.bounds, NSCompositingOperationSourceOver);

    CGFloat pw = 560, ph = 420;
    CGFloat px = (W - pw) * 0.5, py = (H - ph) * 0.5;
    drawGlassRect(NSMakeRect(px, py, pw, ph), 20.0,
                  [NSColor colorWithCalibratedRed:0.06 green:0.08 blue:0.14 alpha:0.90],
                  [NSColor colorWithCalibratedWhite:1.0 alpha:0.22], 1.4);

    NSString* headline = (_snap.position == 1) ? @"VICTORY!" : [NSString stringWithFormat:@"FINISHED %d%@", _snap.position, ordinalSuffix(_snap.position)];
    NSColor* headCol = (_snap.position == 1)
        ? [NSColor colorWithCalibratedRed:1.0 green:0.84 blue:0.22 alpha:1.0]
        : [NSColor whiteColor];
    drawText(headline, NSMakeRect(px, py + ph - 66, pw, 48),
             uiFont(38, NSFontWeightBlack), headCol, NSTextAlignmentCenter);

    // Quick stats strip
    CGFloat statW = (pw - 64) / 3.0;
    struct StatItem { NSString* lbl; NSString* val; };
    StatItem stats[3] = {
        {@"TOTAL TIME", fmtTime(_snap.raceTime)},
        {@"BEST LAP",   fmtTime(_snap.bestLapTime)},
        {@"TOP SPEED",  [NSString stringWithFormat:@"%d KM/H", static_cast<int>(_snap.topSpeedKmh + 0.5f)]}
    };
    for (int i = 0; i < 3; ++i) {
        NSRect sr = NSMakeRect(px + 24 + i * (statW + 8), py + ph - 134, statW, 56);
        drawGlassRect(sr, 10.0, [NSColor colorWithCalibratedWhite:1.0 alpha:0.07],
                      [NSColor colorWithCalibratedWhite:1.0 alpha:0.12], 0.8);
        drawText(stats[i].lbl, NSMakeRect(sr.origin.x, sr.origin.y + 32, sr.size.width, 16),
                 uiFont(10, NSFontWeightHeavy), [NSColor colorWithCalibratedWhite:1.0 alpha:0.55], NSTextAlignmentCenter);
        drawText(stats[i].val, NSMakeRect(sr.origin.x, sr.origin.y + 8, sr.size.width, 22),
                 monoFont(16, NSFontWeightBlack), [NSColor whiteColor], NSTextAlignmentCenter);
    }

    // Standings table
    CGFloat ry = py + ph - 172;
    for (int i = 0; i < apex::kNumCars; ++i) {
        const auto& row = _snap.standings[i];
        NSRect rr = NSMakeRect(px + 24, ry - i * 38, pw - 48, 32);
        NSColor* rf = row.isPlayer
            ? [NSColor colorWithCalibratedRed:0.14 green:0.65 blue:0.95 alpha:0.28]
            : [NSColor colorWithCalibratedWhite:1.0 alpha:0.05];
        drawGlassRect(rr, 8.0, rf, row.isPlayer ? [NSColor colorWithCalibratedRed:0.35 green:0.88 blue:1.0 alpha:0.6] : nil, 1.0);
        const auto& cs = apex::kCarSpecs[row.carSpecIndex];
        drawGlassRect(NSMakeRect(rr.origin.x + 12, rr.origin.y + 10, 10, 12), 2.5,
                      [NSColor colorWithCalibratedRed:cs.bodyColor.x green:cs.bodyColor.y blue:cs.bodyColor.z alpha:1.0], nil, 0);
        drawText([NSString stringWithFormat:@"%d.", row.position],
                 NSMakeRect(rr.origin.x + 28, rr.origin.y + 6, 28, 20), monoFont(13, NSFontWeightBlack), [NSColor whiteColor]);
        drawText([NSString stringWithUTF8String:row.name],
                 NSMakeRect(rr.origin.x + 58, rr.origin.y + 6, 200, 20), uiFont(13, NSFontWeightBold), [NSColor whiteColor]);
        NSString* tStr = row.finished ? fmtTime(row.totalTime) : @"RACING";
        drawText(tStr, NSMakeRect(rr.origin.x + rr.size.width - 130, rr.origin.y + 6, 118, 20),
                 monoFont(13, NSFontWeightBold), [NSColor colorWithCalibratedWhite:1.0 alpha:0.85], NSTextAlignmentRight);
    }

    // Bottom buttons
    CGFloat bw = (pw - 64) / 3.0;
    [self drawButton:NSMakeRect(px + 24, py + 24, bw, 46) title:@"RACE AGAIN" primary:YES active:NO
              action:[self]() { if (_cb.onRestartRace) _cb.onRestartRace(); }];
    [self drawButton:NSMakeRect(px + 32 + bw, py + 24, bw, 46) title:@"NEXT TRACK" primary:NO active:YES
              action:[self]() { if (_cb.onNextTrack) _cb.onNextTrack(); }];
    [self drawButton:NSMakeRect(px + 40 + bw * 2, py + 24, bw, 46) title:@"MENU" primary:NO active:NO
              action:[self]() { if (_cb.onReturnMenu) _cb.onReturnMenu(); }];
}

@end
