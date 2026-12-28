package dev.dsh.stereowindow;

import android.content.Context;
import android.widget.ScrollView;

/** ScrollView whose height grows with content up to a max, so it can scroll when too tall. */
public class MaxHeightScrollView extends ScrollView {
    private final int maxHeightPx;

    public MaxHeightScrollView(Context context, int maxHeightPx) {
        super(context);
        this.maxHeightPx = maxHeightPx;
        setVerticalScrollBarEnabled(false);
    }

    @Override protected void onMeasure(int widthSpec, int heightSpec) {
        super.onMeasure(widthSpec, heightSpec);
        if (maxHeightPx > 0 && getMeasuredHeight() > maxHeightPx) {
            super.onMeasure(widthSpec, MeasureSpec.makeMeasureSpec(maxHeightPx, MeasureSpec.EXACTLY));
        }
    }
}
