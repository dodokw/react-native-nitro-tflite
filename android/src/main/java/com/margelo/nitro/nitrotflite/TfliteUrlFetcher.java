package com.margelo.nitro.nitrotflite;

import android.annotation.SuppressLint;
import android.content.Context;
import android.net.Uri;

import com.facebook.proguard.annotations.DoNotStrip;

import java.io.ByteArrayOutputStream;
import java.io.File;
import java.io.FileInputStream;
import java.io.IOException;
import java.io.InputStream;
import java.lang.ref.WeakReference;
import java.util.Objects;
import java.util.concurrent.TimeUnit;

import okhttp3.OkHttpClient;
import okhttp3.Request;
import okhttp3.Response;
import okhttp3.ResponseBody;

/**
 * Utility class for fetching byte data from URLs.
 * Called from C++ via JNI to load TFLite models.
 */
@DoNotStrip
public class TfliteUrlFetcher {
    private static final long MAX_DOWNLOAD_BYTES = 512L * 1024 * 1024;
    private static WeakReference<Context> weakContext;
    private static final OkHttpClient client = new OkHttpClient.Builder()
            .callTimeout(5, TimeUnit.MINUTES)
            .build();

    // Only messages created here may cross JNI. System exceptions can contain signed URLs.
    private static final class FetchException extends IOException {
        FetchException(String message) { super(message); }
    }

    @DoNotStrip
    private static native void reportProgress(double progress);

    @DoNotStrip
    private static byte[] fetchModel(String url, boolean trackProgress) throws IOException {
        try {
            return fetchByteDataFromUrl(url, trackProgress ? TfliteUrlFetcher::reportProgress : null);
        } catch (FetchException error) {
            throw error;
        } catch (Exception error) {
            throw new IOException("TFLite: Unable to read model data.");
        }
    }

    /** Callback interface for download progress. Called from JNI. */
    @DoNotStrip
    public interface ProgressListener {
        /** @param progress Value in [0.0, 1.0], or -1.0 if content-length is unknown. */
        void onProgress(double progress);
    }

    public static void setContext(Context context) {
        weakContext = new WeakReference<>(context);
    }

    @SuppressLint("DiscouragedApi")
    private static int getResourceId(Context context, String name) {
        return context.getResources().getIdentifier(
                name,
                "raw",
                context.getPackageName()
        );
    }

    @DoNotStrip
    public static byte[] fetchByteDataFromUrl(String url) throws Exception {
        return fetchByteDataFromUrl(url, null);
    }

    @DoNotStrip
    public static byte[] fetchByteDataFromUrl(String url, ProgressListener listener) throws Exception {
        Uri uri = null;
        Integer resourceId = null;
        if (url.contains("://")) {
            uri = Uri.parse(url);
        } else {
            Context context = weakContext != null ? weakContext.get() : null;
            if (context != null) {
                resourceId = getResourceId(context, url);
            }
        }

        if (uri != null) {
            if (Objects.equals(uri.getScheme(), "file")) {
                // The factory reports completion after a successful fetch.
                String path = Objects.requireNonNull(uri.getPath(), "File path cannot be null");
                File file = new File(path);

                if (!file.exists() || !file.canRead()) {
                    throw new FetchException("Model file does not exist or is not readable.");
                }

                if (!file.getName().toLowerCase().endsWith(".tflite")) {
                    throw new FetchException("Only .tflite files are allowed");
                }

                try (FileInputStream stream = new FileInputStream(file)) {
                    return getLocalFileBytes(stream, file);
                }
            } else {
                if (!"http".equalsIgnoreCase(uri.getScheme()) && !"https".equalsIgnoreCase(uri.getScheme())) {
                    throw new FetchException("Unsupported model URL scheme.");
                }
                Request request = new Request.Builder().url(uri.toString()).build();
                try (Response response = client.newCall(request).execute()) {
                    if (!response.isSuccessful() || response.body() == null) {
                        throw new FetchException("TFLite: HTTP " + response.code());
                    }
                    return streamWithProgress(response.body(), listener);
                }
            }
        } else if (resourceId != null && resourceId != 0) {
            Context context = weakContext.get();
            if (context == null) {
                throw new Exception("React Context has already been destroyed!");
            }
            try (InputStream stream = context.getResources().openRawResource(resourceId)) {
                ByteArrayOutputStream byteStream = new ByteArrayOutputStream();
                byte[] buffer = new byte[4096];
                int length;
                while ((length = stream.read(buffer)) != -1) {
                    byteStream.write(buffer, 0, length);
                }
                return byteStream.toByteArray();
            }
        } else {
            throw new FetchException("Invalid model URL or missing bundled resource.");
        }
    }

    /** Stream a ResponseBody while reporting download progress. */
    private static byte[] streamWithProgress(ResponseBody body, ProgressListener listener)
            throws IOException {
        long contentLength = body.contentLength(); // -1 if unknown
        if (contentLength > MAX_DOWNLOAD_BYTES) {
            throw new FetchException("TFLite: Download exceeds 512 MiB.");
        }
        ByteArrayOutputStream out = new ByteArrayOutputStream();
        byte[] buffer = new byte[8192];
        long downloaded = 0;
        int read;
        try (InputStream in = body.byteStream()) {
            while ((read = in.read(buffer)) != -1) {
                downloaded += read;
                if (downloaded > MAX_DOWNLOAD_BYTES) {
                    throw new FetchException("TFLite: Download exceeds 512 MiB.");
                }
                out.write(buffer, 0, read);
                if (listener != null && contentLength > downloaded) {
                    listener.onProgress((double) downloaded / contentLength);
                } else if (listener != null && contentLength < 0 && downloaded == read) {
                    listener.onProgress(-1.0);
                }
            }
        }
        return out.toByteArray();
    }

    private static byte[] getLocalFileBytes(InputStream stream, File file) throws IOException {
        long fileSize = file.length();
        if (fileSize > Integer.MAX_VALUE) {
            throw new IOException("File is too large to read into memory");
        }

        byte[] data = new byte[(int) fileSize];
        int bytesRead = 0;
        int chunk;
        while (bytesRead < fileSize && (chunk = stream.read(data, bytesRead, (int) fileSize - bytesRead)) != -1) {
            bytesRead += chunk;
        }

        if (bytesRead != fileSize) {
            throw new FetchException("Could not completely read model file.");
        }

        return data;
    }
}
