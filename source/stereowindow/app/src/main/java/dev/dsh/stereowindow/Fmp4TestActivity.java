package dev.dsh.stereowindow;

import android.app.Activity;
import android.content.ContentResolver;
import android.content.ContentValues;
import android.content.Intent;
import android.database.Cursor;
import android.net.Uri;
import android.os.Bundle;
import android.provider.MediaStore;
import android.util.Log;

import java.io.File;
import java.io.FileInputStream;
import java.io.OutputStream;

/** Copy a fragmented-MP4 test file into MediaStore and open it in the Quest gallery. */
public class Fmp4TestActivity extends Activity {
    private static final String TAG = "Fmp4Test";

    @Override protected void onCreate(Bundle b) {
        super.onCreate(b);
        try {
            File src = new File("/data/local/tmp/frag12.mp4");
            Log.i(TAG, "src exists=" + src.exists() + " len=" + src.length());
            ContentResolver cr = getContentResolver();
            ContentValues v = new ContentValues();
            v.put(MediaStore.Video.Media.DISPLAY_NAME, "fmp4test.mp4");
            v.put(MediaStore.Video.Media.MIME_TYPE, "video/mp4");
            v.put(MediaStore.Video.Media.RELATIVE_PATH, "Movies/StereoWindow");
            v.put(MediaStore.Video.Media.IS_PENDING, 1);
            Uri uri = cr.insert(MediaStore.Video.Media.EXTERNAL_CONTENT_URI, v);
            Log.i(TAG, "inserted " + uri);
            try (FileInputStream in = new FileInputStream(src);
                 OutputStream out = cr.openOutputStream(uri)) {
                byte[] buf = new byte[1 << 16];
                int n; long total = 0;
                while ((n = in.read(buf)) > 0) { out.write(buf, 0, n); total += n; }
                Log.i(TAG, "copied " + total);
            }
            ContentValues done = new ContentValues();
            done.put(MediaStore.Video.Media.IS_PENDING, 0);
            cr.update(uri, done, null, null);

            Cursor c = cr.query(uri, new String[]{MediaStore.Video.Media._ID,
                    MediaStore.Video.Media.DURATION, MediaStore.Video.Media.SIZE,
                    MediaStore.Video.Media.WIDTH, MediaStore.Video.Media.HEIGHT}, null, null, null);
            if (c != null) {
                if (c.moveToFirst()) Log.i(TAG, "row id=" + c.getLong(0) + " dur=" + c.getLong(1)
                        + " size=" + c.getLong(2) + " w=" + c.getInt(3) + " h=" + c.getInt(4));
                c.close();
            }
            Intent i = new Intent(Intent.ACTION_VIEW);
            i.setDataAndType(uri, "video/mp4");
            i.addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION);
            i.setComponent(new android.content.ComponentName("com.oculus.hzosgallery",
                    "com.oculus.hzosgallery.HzOSGalleryActivity"));
            startActivity(i);
            Log.i(TAG, "gallery launched " + uri);
        } catch (Throwable t) { Log.e(TAG, "fail", t); }
        finish();
    }
}
