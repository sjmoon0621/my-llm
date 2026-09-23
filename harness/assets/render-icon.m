#import <AppKit/AppKit.h>

static void Fail(NSString *message) {
    fprintf(stderr, "render-icon: %s\n", message.UTF8String);
    exit(2);
}

static CGFloat SVGNumber(NSXMLElement *element, NSString *name) {
    NSString *string = [[element attributeForName:name] stringValue];
    if (string == nil) {
        Fail([NSString stringWithFormat:@"missing %@", name]);
    }
    return string.doubleValue;
}

static NSColor *SVGColor(NSString *string) {
    NSString *hex = [string stringByTrimmingCharactersInSet:
        [NSCharacterSet characterSetWithCharactersInString:@"#"]];
    unsigned value = 0;
    NSScanner *scanner = [NSScanner scannerWithString:hex];
    if (hex.length != 6 || ![scanner scanHexInt:&value]) {
        Fail([NSString stringWithFormat:@"invalid color %@", string]);
    }
    return [NSColor colorWithSRGBRed:((value >> 16) & 0xff) / 255.0
                               green:((value >> 8) & 0xff) / 255.0
                                blue:(value & 0xff) / 255.0
                               alpha:1.0];
}

static NSArray<NSNumber *> *PathCoordinates(NSString *data) {
    NSString *normalized = [data stringByReplacingOccurrencesOfString:@"M" withString:@" "];
    normalized = [normalized stringByReplacingOccurrencesOfString:@"L" withString:@" "];
    normalized = [normalized stringByReplacingOccurrencesOfString:@"," withString:@" "];

    NSMutableArray<NSNumber *> *coordinates = [NSMutableArray array];
    for (NSString *part in [normalized componentsSeparatedByCharactersInSet:
            [NSCharacterSet whitespaceAndNewlineCharacterSet]]) {
        if (part.length > 0) {
            [coordinates addObject:@(part.doubleValue)];
        }
    }
    if (coordinates.count < 4 || coordinates.count % 2 != 0) {
        Fail(@"path supports only M/L coordinate pairs");
    }
    return coordinates;
}

int main(int argc, const char *argv[]) {
    @autoreleasepool {
        if (argc != 3) {
            Fail(@"usage: render-icon INPUT.svg OUTPUT.png");
        }

        NSURL *svgURL = [NSURL fileURLWithPath:[NSString stringWithUTF8String:argv[1]]];
        NSURL *outputURL = [NSURL fileURLWithPath:[NSString stringWithUTF8String:argv[2]]];
        NSError *error = nil;
        NSXMLDocument *document = [[NSXMLDocument alloc] initWithContentsOfURL:svgURL
            options:0 error:&error];
        if (document == nil) {
            Fail(error.localizedDescription);
        }
        NSXMLElement *root = document.rootElement;
        NSInteger width = lround(SVGNumber(root, @"width"));
        NSInteger height = lround(SVGNumber(root, @"height"));

        NSBitmapImageRep *bitmap = [[NSBitmapImageRep alloc]
            initWithBitmapDataPlanes:NULL
            pixelsWide:width
            pixelsHigh:height
            bitsPerSample:8
            samplesPerPixel:4
            hasAlpha:YES
            isPlanar:NO
            colorSpaceName:NSDeviceRGBColorSpace
            bytesPerRow:width * 4
            bitsPerPixel:32];
        if (bitmap == nil) {
            Fail(@"could not create RGBA bitmap");
        }

        NSGraphicsContext *graphics = [NSGraphicsContext graphicsContextWithBitmapImageRep:bitmap];
        CGContextRef context = graphics.CGContext;
        CGContextClearRect(context, CGRectMake(0, 0, width, height));
        CGContextTranslateCTM(context, 0, height);
        CGContextScaleCTM(context, 1, -1);
        CGContextSetAllowsAntialiasing(context, true);
        CGContextSetShouldAntialias(context, true);

        for (NSXMLNode *node in root.children) {
            if (node.kind != NSXMLElementKind) {
                continue;
            }
            NSXMLElement *element = (NSXMLElement *)node;
            NSString *name = element.localName ?: element.name;

            if ([name isEqualToString:@"rect"]) {
                CGRect rect = CGRectMake(
                    SVGNumber(element, @"x"),
                    SVGNumber(element, @"y"),
                    SVGNumber(element, @"width"),
                    SVGNumber(element, @"height")
                );
                CGFloat radius = SVGNumber(element, @"rx");
                CGPathRef path = CGPathCreateWithRoundedRect(rect, radius, radius, NULL);
                NSString *fill = [[element attributeForName:@"fill"] stringValue];
                if (fill != nil && ![fill isEqualToString:@"none"]) {
                    CGContextAddPath(context, path);
                    CGContextSetFillColorWithColor(context, SVGColor(fill).CGColor);
                    CGContextFillPath(context);
                }
                NSString *stroke = [[element attributeForName:@"stroke"] stringValue];
                if (stroke != nil && ![stroke isEqualToString:@"none"]) {
                    CGContextAddPath(context, path);
                    CGContextSetStrokeColorWithColor(context, SVGColor(stroke).CGColor);
                    CGContextSetLineWidth(context, SVGNumber(element, @"stroke-width"));
                    CGContextStrokePath(context);
                }
                CGPathRelease(path);
                continue;
            }

            if ([name isEqualToString:@"path"]) {
                NSString *data = [[element attributeForName:@"d"] stringValue];
                if (data == nil) {
                    Fail(@"path is missing d");
                }
                NSArray<NSNumber *> *coordinates = PathCoordinates(data);
                CGMutablePathRef path = CGPathCreateMutable();
                CGPathMoveToPoint(path, NULL, coordinates[0].doubleValue, coordinates[1].doubleValue);
                for (NSUInteger index = 2; index < coordinates.count; index += 2) {
                    CGPathAddLineToPoint(path, NULL,
                        coordinates[index].doubleValue, coordinates[index + 1].doubleValue);
                }
                CGContextAddPath(context, path);
                CGContextSetStrokeColorWithColor(context,
                    SVGColor([[element attributeForName:@"stroke"] stringValue]).CGColor);
                CGContextSetLineWidth(context, SVGNumber(element, @"stroke-width"));
                if ([[[element attributeForName:@"stroke-linecap"] stringValue]
                        isEqualToString:@"round"]) {
                    CGContextSetLineCap(context, kCGLineCapRound);
                }
                if ([[[element attributeForName:@"stroke-linejoin"] stringValue]
                        isEqualToString:@"round"]) {
                    CGContextSetLineJoin(context, kCGLineJoinRound);
                }
                CGContextStrokePath(context);
                CGPathRelease(path);
            }
        }

        NSData *png = [bitmap representationUsingType:NSBitmapImageFileTypePNG properties:@{}];
        if (png == nil || ![png writeToURL:outputURL options:NSDataWritingAtomic error:&error]) {
            Fail(error.localizedDescription ?: @"could not encode PNG");
        }
    }
    return 0;
}
