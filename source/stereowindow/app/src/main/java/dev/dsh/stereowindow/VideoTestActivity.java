package dev.dsh.stereowindow;

import android.app.Activity;
import android.content.ComponentName;
import android.content.Intent;
import android.database.Cursor;
import android.net.Uri;
import android.os.Bundle;
import android.provider.MediaStore;
import android.util.Log;

/**
 * Test: open a system-known video in the Quest gallery ("媒体库") via ACTION_VIEW,
 * the same way the system "打开方式" chooser does when you pick 媒体库.
 */
public class VideoTestActivity extends Activity {
    private static final String TAG = "VideoTest";

    @Override
    protected void onCreate(Bundle savedInstanceState) {
        super.onCreate(savedInstanceState);
        try {
            Cursor c = getContentResolver().query(
                    MediaStore.Video.Media.EXTERNAL_CONTENT_URI,
                    new String[]{MediaStore.Video.Media._ID, MediaStore.Video.Media.DISPLAY_NAME},
                    null, null, MediaStore.Video.Media._ID);
            if (c == null) { Log.i(TAG, "cursor null"); return; }
            Log.i(TAG, "video rows=" + c.getCount());
            if (c.moveToFirst()) {
                long id = c.getLong(0);
                String name = c.getString(1);
                Uri uri = Uri.withAppendedPath(MediaStore.Video.Media.EXTERNAL_CONTENT_URI, String.valueOf(id));
                Log.i(TAG, "opening id=" + id + " name=" + name + " uri=" + uri);
                Intent i = new Intent(Intent.ACTION_VIEW);
                i.setDataAndType(uri, "video/mp4");
                i.addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION);
                i.setComponent(new ComponentName("com.oculus.hzosgallery",
                        "com.oculus.hzosgallery.HzOSGalleryActivity"));
                Log.i(TAG, "start gallery " + i);
                startActivity(i);
            }
            c.close();
        } catch (Throwable t) {
            Log.e(TAG, "fail", t);
        }
    }
}
