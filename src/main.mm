#import <Cocoa/Cocoa.h>
#import <Metal/Metal.h>
#import <MetalKit/MetalKit.h>
#import <QuartzCore/QuartzCore.h>
#include "audio.hpp"
#include "game.hpp"
#include "hud_view.hpp"
#include "renderer.hpp"
#include <memory>

@interface GameViewController : NSObject <MTKViewDelegate, NSWindowDelegate> {
    std::unique_ptr<apex::GameEngine> _game;
    std::unique_ptr<apex::MetalRenderer> _renderer;
    std::unique_ptr<apex::AudioEngine> _audio;
    MTKView* _mtkView;
    HudOverlayView* _hudView;
    apex::InputState _input;
    double _lastFrameTime;
    float _fpsSmooth;
}
- (instancetype)initWithMTKView:(MTKView*)mtkView hudView:(HudOverlayView*)hudView;
- (void)handleKeyDown:(NSEvent*)event;
- (void)handleKeyUp:(NSEvent*)event;
- (void)handleFlagsChanged:(NSEvent*)event;
@end

@implementation GameViewController

- (instancetype)initWithMTKView:(MTKView*)mtkView hudView:(HudOverlayView*)hudView {
    self = [super init];
    if (self) {
        _mtkView = mtkView;
        _hudView = hudView;
        _lastFrameTime = CACurrentMediaTime();
        _fpsSmooth = 60.0f;

        _audio = std::make_unique<apex::AudioEngine>();
        _audio->start();

        _renderer = std::make_unique<apex::MetalRenderer>(mtkView.device, mtkView);
        _game = std::make_unique<apex::GameEngine>();

        __weak GameViewController* weakSelf = self;
        _game->setSfxCallback([weakSelf](apex::SfxEvent ev, float gain) {
            GameViewController* s = weakSelf;
            if (s && s->_audio) s->_audio->triggerSfx(ev, gain);
        });
        _game->setTrackChangedCallback([weakSelf](const apex::TrackData& td) {
            GameViewController* s = weakSelf;
            if (s && s->_renderer) s->_renderer->uploadTrack(td);
        });

        // Upload initial track immediately!
        _renderer->uploadTrack(_game->track());

        apex::HudCallbacks cbs;
        cbs.onSelectTrack = [weakSelf](int idx) { if (auto s = weakSelf) s->_game->loadTrack(idx); };
        cbs.onSelectCar   = [weakSelf](int idx) { if (auto s = weakSelf) s->_game->selectCar(idx); };
        cbs.onSelectLaps  = [weakSelf](int l)   { if (auto s = weakSelf) s->_game->selectLaps(l); };
        cbs.onStartRace   = [weakSelf]()        { if (auto s = weakSelf) s->_game->startRace(); };
        cbs.onRestartRace = [weakSelf]()        { if (auto s = weakSelf) s->_game->restartRace(); };
        cbs.onNextTrack   = [weakSelf]()        { if (auto s = weakSelf) s->_game->nextTrackAndRace(); };
        cbs.onResume      = [weakSelf]()        { if (auto s = weakSelf) s->_game->togglePause(); };
        cbs.onReturnMenu  = [weakSelf]()        { if (auto s = weakSelf) s->_game->returnToMenu(); };
        cbs.onToggleMute  = [weakSelf]()        { if (auto s = weakSelf) s->_game->toggleMute(); };
        cbs.onCycleCamera = [weakSelf]()        { if (auto s = weakSelf) s->_game->cycleCameraMode(); };
        [_hudView setCallbacks:std::move(cbs)];

        mtkView.delegate = self;
    }
    return self;
}

- (void)mtkView:(MTKView*)view drawableSizeWillChange:(CGSize)size {}

- (void)drawInMTKView:(MTKView*)view {
    double now = CACurrentMediaTime();
    float dt = static_cast<float>(now - _lastFrameTime);
    _lastFrameTime = now;
    if (dt <= 0.0f || dt > 0.25f) dt = 1.0f / 60.0f;
    _fpsSmooth = _fpsSmooth * 0.92f + (1.0f / dt) * 0.08f;

    _game->update(dt, _input);
    _audio->update(_game->buildAudioState());

    MTLRenderPassDescriptor* rpd = view.currentRenderPassDescriptor;
    id<CAMetalDrawable> drawable = view.currentDrawable;
    if (rpd && drawable) {
        static id<MTLCommandQueue> sQueue = nil;
        if (!sQueue) sQueue = [view.device newCommandQueue];
        id<MTLCommandBuffer> cmdBuf = [sQueue commandBuffer];
        CGSize ds = view.drawableSize;
        _renderer->render(cmdBuf, rpd, *_game, static_cast<float>(ds.width), static_cast<float>(ds.height));
        [cmdBuf presentDrawable:drawable];
        [cmdBuf commit];
    }

    [_hudView updateSnapshot:_game->buildHudSnapshot(_fpsSmooth)];
}

- (void)handleKeyDown:(NSEvent*)event {
    if (event.isARepeat) return;
    unsigned short kc = event.keyCode;
    switch (kc) {
        case 13: case 126: _input.throttle = true; break;   // W / Up
        case 1:  case 125: _input.brake = true; break;      // S / Down
        case 0:  case 123: _input.left = true; break;       // A / Left
        case 2:  case 124: _input.right = true; break;      // D / Right
        case 49:                                            // Space (handbrake or start from menu)
            if (_game->phase() == apex::GamePhase::Menu) {
                _game->startRace();
            } else {
                _input.handbrake = true;
            }
            break;
        case 36:                                            // Return
            if (_game->phase() == apex::GamePhase::Menu || _game->phase() == apex::GamePhase::Finished) {
                _game->startRace();
            }
            break;
        case 8:  _game->cycleCameraMode(); break;           // C
        case 46: _game->toggleMute(); break;                // M
        case 35: case 53: _game->togglePause(); break;      // P / Esc
        case 15:                                            // R quick restart during race/pause/finish
            if (_game->phase() != apex::GamePhase::Menu) {
                _game->restartRace();
            }
            break;
        default: break;
    }
}

- (void)handleKeyUp:(NSEvent*)event {
    unsigned short kc = event.keyCode;
    switch (kc) {
        case 13: case 126: _input.throttle = false; break;
        case 1:  case 125: _input.brake = false; break;
        case 0:  case 123: _input.left = false; break;
        case 2:  case 124: _input.right = false; break;
        case 49: _input.handbrake = false; break;
        default: break;
    }
}

- (void)handleFlagsChanged:(NSEvent*)event {
    NSEventModifierFlags flags = event.modifierFlags;
    _input.boost = (flags & NSEventModifierFlagShift) != 0;
}

- (void)windowWillClose:(NSNotification*)notification {
    _audio->stop();
    [NSApp terminate:nil];
}

@end

@interface GameWindow : NSWindow
@property (nonatomic, weak) GameViewController* gameController;
@end

@implementation GameWindow
- (void)keyDown:(NSEvent*)event {
    [self.gameController handleKeyDown:event];
}
- (void)keyUp:(NSEvent*)event {
    [self.gameController handleKeyUp:event];
}
- (void)flagsChanged:(NSEvent*)event {
    [self.gameController handleFlagsChanged:event];
}
- (BOOL)acceptsFirstResponder { return YES; }
@end

@interface AppDelegate : NSObject <NSApplicationDelegate> {
    GameWindow* _window;
    GameViewController* _controller;
}
@end

@implementation AppDelegate

- (void)applicationDidFinishLaunching:(NSNotification*)notification {
    id<MTLDevice> device = MTLCreateSystemDefaultDevice();
    if (!device) {
        NSAlert* alert = [[NSAlert alloc] init];
        alert.messageText = @"Metal is not supported on this Mac.";
        [alert runModal];
        [NSApp terminate:nil];
        return;
    }

    NSRect frame = NSMakeRect(0, 0, 1280, 760);
    NSUInteger style = NSWindowStyleMaskTitled | NSWindowStyleMaskClosable |
                       NSWindowStyleMaskMiniaturizable | NSWindowStyleMaskResizable;
    _window = [[GameWindow alloc] initWithContentRect:frame
                                            styleMask:style
                                              backing:NSBackingStoreBuffered
                                                defer:NO];
    _window.title = @"Apex Rush — Native Metal 3D Racing";
    _window.minSize = NSMakeSize(900, 560);
    [_window center];

    NSView* container = [[NSView alloc] initWithFrame:frame];
    container.autoresizingMask = NSViewWidthSizable | NSViewHeightSizable;

    MTKView* mtkView = [[MTKView alloc] initWithFrame:frame device:device];
    mtkView.autoresizingMask = NSViewWidthSizable | NSViewHeightSizable;
    mtkView.colorPixelFormat = MTLPixelFormatBGRA8Unorm_sRGB;
    mtkView.depthStencilPixelFormat = MTLPixelFormatDepth32Float;
    mtkView.sampleCount = 4; // Crisp 4x hardware MSAA on Apple Silicon!
    mtkView.preferredFramesPerSecond = 120; // ProMotion 120 Hz native!
    mtkView.clearColor = MTLClearColorMake(0.10, 0.14, 0.22, 1.0);
    [container addSubview:mtkView];

    HudOverlayView* hudView = [[HudOverlayView alloc] initWithFrame:frame];
    hudView.autoresizingMask = NSViewWidthSizable | NSViewHeightSizable;
    [container addSubview:hudView];

    _window.contentView = container;
    _controller = [[GameViewController alloc] initWithMTKView:mtkView hudView:hudView];
    _window.gameController = _controller;
    _window.delegate = _controller;

    [_window makeKeyAndOrderFront:nil];
    [NSApp activateIgnoringOtherApps:YES];

    // Minimal native macOS menu bar (Cmd+Q quit, Cmd+F fullscreen)
    NSMenu* mainMenu = [[NSMenu alloc] init];
    NSMenuItem* appItem = [[NSMenuItem alloc] init];
    [mainMenu addItem:appItem];
    NSMenu* appMenu = [[NSMenu alloc] init];
    [appMenu addItemWithTitle:@"Toggle Full Screen" action:@selector(toggleFullScreen:) keyEquivalent:@"f"];
    [appMenu addItem:[NSMenuItem separatorItem]];
    [appMenu addItemWithTitle:@"Quit Apex Rush" action:@selector(terminate:) keyEquivalent:@"q"];
    appItem.submenu = appMenu;
    [NSApp setMainMenu:mainMenu];
}

- (BOOL)applicationShouldTerminateAfterLastWindowClosed:(NSApplication*)sender {
    return YES;
}

@end

int main(int argc, const char* argv[]) {
    @autoreleasepool {
        NSApplication* app = [NSApplication sharedApplication];
        [app setActivationPolicy:NSApplicationActivationPolicyRegular];
        AppDelegate* delegate = [[AppDelegate alloc] init];
        app.delegate = delegate;
        [app run];
    }
    return 0;
}
