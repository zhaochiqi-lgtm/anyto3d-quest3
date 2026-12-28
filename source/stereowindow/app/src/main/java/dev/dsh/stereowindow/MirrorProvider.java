package dev.dsh.stereowindow;

import android.content.ContentProvider;
import android.content.ContentValues;
import android.database.Cursor;
import android.net.Uri;
import android.os.ParcelFileDescriptor;
import android.util.Log;

import java.io.File;
import java.io.FileNotFoundException;

/**
 * Serves a content:// video URI from our own app so the Quest gallery (媒体库) can
 * play a "mirror" video without going through MediaStore.
 */
public class MirrorProvider extends ContentProvider {
    public static final String AUTHORITY = "dev.dsh.stereowindow.mirror";
    public static final String URL = "content://" + AUTHORITY + "/probe.mp4";
    private static final String TAG = "MirrorProvider";

    @Override public boolean onCreate() { return true; }

    @Override public ParcelFileDescriptor openFile(Uri uri, String mode) throws FileNotFoundException {
        File f = new File(getContext().getFilesDir(), "probe.mp4");
        if (!f.exists()) f = new File("/data/local/tmp/probe.mp4");
        Log.i(TAG, "openFile " + uri + " -> " + f + " exists=" + f.exists() + " size=" + f.length());
        return ParcelFileDescriptor.open(f, ParcelFileDescriptor.MODE_READ_ONLY);
    }

    @Override public Cursor query(Uri uri, String[] p, String s, String[] a, String o) { return null; }
    @Override public String getType(Uri uri) { return "video/mp4"; }
    @Override public Uri insert(Uri uri, ContentValues v) { return null; }
    @Override public int delete(Uri uri, String s, String[] a) { return 0; }
    @Override public int update(Uri uri, ContentValues v, String s, String[] a) { return 0; }
}
