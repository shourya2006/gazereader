# Where every text line sits in the PDF, and in the viewer's layout.
# Knowing the lines is what lets a noisy gaze estimate snap to the line being read.


class TextLine:
    def __init__(self, page, x0, y0, x1, y1):
        self.page = page
        self.x0, self.y0, self.x1, self.y1 = x0, y0, x1, y1   # PDF points


class LayoutLine:
    def __init__(self, id, page, x0, y0, x1, y1, last):
        self.id = id   # position in reading order across the whole document
        self.page = page
        self.x0, self.y0, self.x1, self.y1 = x0, y0, x1, y1   # viewer pixels
        self.last = last

    @property
    def cx(self):
        return (self.x0 + self.x1) / 2

    @property
    def cy(self):
        return (self.y0 + self.y1) / 2

    @property
    def width(self):
        return self.x1 - self.x0

    @property
    def height(self):
        return self.y1 - self.y0


def pageLines(page, pg, minW = 20.0):
    lst = []
    for block in page.get_text('dict')['blocks']:
        if block.get('type') != 0:
            continue
        for line in block['lines']:
            dx, dy = line.get('dir', (1, 0))
            if abs(dy) > 0.1:   # rotated / vertical text
                continue
            text = ''.join(s['text'] for s in line['spans']).strip()
            if not text:
                continue
            x0, y0, x1, y1 = line['bbox']
            if x1 - x0 < minW:   # page numbers, stray symbols
                continue
            lst.append(TextLine(pg, x0, y0, x1, y1))


    # PDFs often split one visual line into pieces: join pieces on the same row
    # that are close together (but keep separate columns apart)
    res = []
    for ln in lst:
        if res:
            prev = res[-1]
            h = prev.y1 - prev.y0
            same = abs((prev.y0 + prev.y1) / 2 - (ln.y0 + ln.y1) / 2) < 0.5 * h
            close = 0 <= ln.x0 - prev.x1 < 3 * h
            if same and close:
                res[-1] = TextLine(prev.page, prev.x0, min(prev.y0, ln.y0), ln.x1, max(prev.y1, ln.y1))
                continue
        res.append(ln)
    return res


def getLines(doc):
    return [pageLines(doc[i], i) for i in range(doc.page_count)]


def mkLayout(perPage, offs, zoom):
    res = []
    for pg in range(len(perPage)):
        lines = perPage[pg]
        ox, oy = offs[pg][0], offs[pg][1]
        for i in range(len(lines)):
            ln = lines[i]
            res.append(LayoutLine(len(res), pg,
                                  ox + ln.x0 * zoom, oy + ln.y0 * zoom,
                                  ox + ln.x1 * zoom, oy + ln.y1 * zoom,
                                  i == len(lines) - 1))
    return res
