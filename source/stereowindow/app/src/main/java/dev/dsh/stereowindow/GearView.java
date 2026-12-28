package dev.dsh.stereowindow;

import android.content.Context;
import android.graphics.Canvas;
import android.graphics.Color;
import android.graphics.Paint;
import android.graphics.Path;
import android.view.View;

/** Large white gear icon used as the in-playback settings button. */
public class GearView extends View {
    private final Paint fill = new Paint(Paint.ANTI_ALIAS_FLAG);
    private final Paint shadow = new Paint(Paint.ANTI_ALIAS_FLAG);
    private final Path gearPath = new Path();

    public GearView(Context context) {
        super(context);
        fill.setColor(Color.WHITE);
        shadow.setColor(0x66000000);
        setClickable(true);
        setFocusable(false);
        setContentDescription("设置");
    }

    private void buildPath(int w, int h) {
        gearPath.reset();
        float cx = w / 2f, cy = h / 2f;
        float rTip = Math.min(w, h) * 0.40f;
        float rRoot = rTip * 0.78f;
        int teeth = 8;
        double pitch = Math.PI * 2 / teeth;
        for (int i = 0; i < teeth; i++) {
            double c = i * pitch;
            double a0 = c - pitch * 0.30, a1 = c - pitch * 0.19;
            double a2 = c + pitch * 0.19, a3 = c + pitch * 0.30;
            float x0 = cx + (float) Math.cos(a0) * rRoot, y0 = cy + (float) Math.sin(a0) * rRoot;
            if (i == 0) gearPath.moveTo(x0, y0); else gearPath.lineTo(x0, y0);
            gearPath.lineTo(cx + (float) Math.cos(a1) * rTip, cy + (float) Math.sin(a1) * rTip);
            gearPath.lineTo(cx + (float) Math.cos(a2) * rTip, cy + (float) Math.sin(a2) * rTip);
            gearPath.lineTo(cx + (float) Math.cos(a3) * rRoot, cy + (float) Math.sin(a3) * rRoot);
        }
        gearPath.close();
        gearPath.addCircle(cx, cy, rTip * 0.36f, Path.Direction.CCW);
        gearPath.setFillType(Path.FillType.EVEN_ODD);
    }

    @Override protected void onDraw(Canvas canvas) {
        buildPath(getWidth(), getHeight());
        canvas.save();
        canvas.translate(getWidth() * 0.012f, getHeight() * 0.024f);
        canvas.drawPath(gearPath, shadow);
        canvas.restore();
        canvas.drawPath(gearPath, fill);
    }
}
