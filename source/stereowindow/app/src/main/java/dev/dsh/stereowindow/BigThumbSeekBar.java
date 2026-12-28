package dev.dsh.stereowindow;

import android.content.Context;
import android.graphics.Canvas;
import android.graphics.ColorFilter;
import android.graphics.Paint;
import android.graphics.PixelFormat;
import android.graphics.drawable.Drawable;
import android.view.MotionEvent;
import android.widget.SeekBar;

/** SeekBar with a custom thumb that grows while pressed/dragged. */
public class BigThumbSeekBar extends SeekBar {
    private final ThumbDrawable thumbDrawable;

    public BigThumbSeekBar(Context context) {
        super(context);
        thumbDrawable = new ThumbDrawable(context.getResources().getDisplayMetrics().density);
        setThumb(thumbDrawable);
        setSplitTrack(false);
    }

    public void setThumbActive(boolean active) {
        thumbDrawable.setActive(active);
    }

    @Override public boolean onTouchEvent(MotionEvent ev) {
        int action = ev.getActionMasked();
        if (action == MotionEvent.ACTION_DOWN) thumbDrawable.setActive(true);
        boolean handled = super.onTouchEvent(ev);
        if (action == MotionEvent.ACTION_UP || action == MotionEvent.ACTION_CANCEL) {
            thumbDrawable.setActive(false);
        }
        return handled;
    }

    private static class ThumbDrawable extends Drawable {
        private final float d;
        private final Paint p = new Paint(Paint.ANTI_ALIAS_FLAG);
        private boolean active = false;

        ThumbDrawable(float density) { d = density; }

        void setActive(boolean a) {
            if (active != a) { active = a; invalidateSelf(); }
        }

        @Override public void draw(Canvas c) {
            float cx = getBounds().exactCenterX();
            float cy = getBounds().exactCenterY();
            float r = (active ? 16f : 11f) * d;
            if (active) {
                p.setColor(0x332D7FF9);
                c.drawCircle(cx, cy, r + 5f * d, p);
            }
            p.setColor(0x55000000);
            c.drawCircle(cx, cy + 1.5f * d, r, p);
            p.setColor(active ? 0xFF2D7FF9 : 0xFF3A8BFF);
            c.drawCircle(cx, cy, r, p);
            p.setColor(0x40FFFFFF);
            c.drawCircle(cx, cy, r * 0.48f, p);
        }

        @Override public void setAlpha(int alpha) {}
        @Override public void setColorFilter(ColorFilter colorFilter) {}
        @Override public int getOpacity() { return PixelFormat.TRANSLUCENT; }
        @Override public int getIntrinsicWidth() { return (int) (52 * d); }
        @Override public int getIntrinsicHeight() { return (int) (52 * d); }
    }
}
