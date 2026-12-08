/*
 * callback audio output driver
 *
 * This file is part of mpv.
 *
 * mpv is free software; you can redistribute it and/or
 * modify it under the terms of the GNU Lesser General Public
 * License as published by the Free Software Foundation; either
 * version 2.1 of the License, or (at your option) any later version.
 *
 * mpv is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
 * GNU Lesser General Public License for more details.
 *
 * You should have received a copy of the GNU Lesser General Public
 * License along with mpv.  If not, see <http://www.gnu.org/licenses/>.
 */

#include <limits.h>
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#include <libavutil/bswap.h>

#include "mpv_talloc.h"

#include "audio/chmap.h"
#include "audio/chmap_sel.h"
#include "audio/format.h"
#include "common/common.h"
#include "common/global.h"
#include "common/msg.h"
#include "options/m_option.h"
#include "osdep/endian.h"
#include "osdep/threads.h"
#include "osdep/timer.h"
#include "player/client.h"

#include "ao.h"
#include "internal.h"

struct cb_chunk {
    struct cb_chunk *next;
    int samples;
    size_t bytes;
    uint64_t sequence;
    uint64_t reset_epoch;
    uint8_t data[];
};

struct cb_ctrl {
    struct cb_ctrl *next;
    int event;
    uint64_t sequence;
    uint64_t reset_epoch;
};

struct priv {
    mp_mutex lock;
    mp_cond wakeup;
    mp_thread thread;
    bool thread_valid;

    bool terminate;
    bool paused;
    bool playing;
    double last_time;
    double buffered;

    float bufferlen;
    int outburst;
    int queue_limit_samples;
    int queued_samples;
    struct cb_chunk *first;
    struct cb_chunk *last;
    struct cb_ctrl *ctrl_first;
    struct cb_ctrl *ctrl_last;
    uint64_t next_sequence;
    uint64_t reset_epoch;
    uint64_t dropped_samples;

    bool mono_fast;
    bool stereo_fast;
    int stereo_fl_idx;
    int stereo_fr_idx;
    float left_gain[MP_NUM_CHANNELS];
    float right_gain[MP_NUM_CHANNELS];

    int16_t *planar_left;
    int16_t *planar_right;
    int16_t *planar_mono;
    int planar_cap;
};

static MP_THREAD_VOID callback_thread(void *arg);

static inline int16_t read_s16le(const int16_t *ptr)
{
#if BYTE_ORDER == BIG_ENDIAN
    uint16_t v;
    memcpy(&v, ptr, sizeof(v));
    return (int16_t)av_bswap16(v);
#else
    return *ptr;
#endif
}

static inline void write_s16le(int16_t *ptr, int16_t val)
{
#if BYTE_ORDER == BIG_ENDIAN
    uint16_t v = av_bswap16((uint16_t)val);
    memcpy(ptr, &v, sizeof(v));
#else
    *ptr = val;
#endif
}

static void init_channel_mix_matrix(struct ao *ao, struct priv *p)
{
    int ch = ao->channels.num;
    p->mono_fast = (ch == 1);
    p->stereo_fast = false;
    p->stereo_fl_idx = -1;
    p->stereo_fr_idx = -1;

    if (ch == 2) {
        int fl = -1, fr = -1;
        for (int n = 0; n < 2; n++) {
            int sp = ao->channels.speaker[n];
            if (sp == MP_SPEAKER_ID_FL || sp == MP_SPEAKER_ID_DL)
                fl = n;
            else if (sp == MP_SPEAKER_ID_FR || sp == MP_SPEAKER_ID_DR)
                fr = n;
        }
        if (fl >= 0 && fr >= 0) {
            p->stereo_fast = true;
            p->stereo_fl_idx = fl;
            p->stereo_fr_idx = fr;
        }
    }

    float sum_l = 0.0f;
    float sum_r = 0.0f;
    const float k_center = 0.70710678f;
    const float k_surround = 0.70710678f;
    const float k_lfe = 0.5f;

    for (int n = 0; n < ch; n++) {
        float gl = 0.0f;
        float gr = 0.0f;
        switch (ao->channels.speaker[n]) {
        case MP_SPEAKER_ID_FL:
        case MP_SPEAKER_ID_DL:
        case MP_SPEAKER_ID_WL:
        case MP_SPEAKER_ID_FLC:
        case MP_SPEAKER_ID_TFL:
        case MP_SPEAKER_ID_BFL:
            gl = 1.0f;
            break;
        case MP_SPEAKER_ID_FR:
        case MP_SPEAKER_ID_DR:
        case MP_SPEAKER_ID_WR:
        case MP_SPEAKER_ID_FRC:
        case MP_SPEAKER_ID_TFR:
        case MP_SPEAKER_ID_BFR:
            gr = 1.0f;
            break;
        case MP_SPEAKER_ID_BL:
        case MP_SPEAKER_ID_SL:
        case MP_SPEAKER_ID_SDL:
        case MP_SPEAKER_ID_TBL:
        case MP_SPEAKER_ID_TSL:
            gl = k_surround;
            break;
        case MP_SPEAKER_ID_BR:
        case MP_SPEAKER_ID_SR:
        case MP_SPEAKER_ID_SDR:
        case MP_SPEAKER_ID_TBR:
        case MP_SPEAKER_ID_TSR:
            gr = k_surround;
            break;
        case MP_SPEAKER_ID_FC:
        case MP_SPEAKER_ID_BC:
        case MP_SPEAKER_ID_TC:
        case MP_SPEAKER_ID_TFC:
        case MP_SPEAKER_ID_TBC:
        case MP_SPEAKER_ID_BFC:
            gl = k_center;
            gr = k_center;
            break;
        case MP_SPEAKER_ID_LFE:
        case MP_SPEAKER_ID_LFE2:
            gl = k_lfe;
            gr = k_lfe;
            break;
        case MP_SPEAKER_ID_NA:
            break;
        default:
            gl = k_center;
            gr = k_center;
            break;
        }
        p->left_gain[n] = gl;
        p->right_gain[n] = gr;
        sum_l += gl;
        sum_r += gr;
    }

    float max_sum = MPMAX(1.0f, MPMAX(sum_l, sum_r));
    if (max_sum > 1.0f) {
        float inv = 1.0f / max_sum;
        for (int n = 0; n < ch; n++) {
            p->left_gain[n] *= inv;
            p->right_gain[n] *= inv;
        }
    }
}

static bool ensure_planar_buffers(struct priv *p, int samples)
{
    if (samples <= p->planar_cap)
        return p->planar_left && p->planar_right && p->planar_mono;

    int16_t *l = talloc_realloc(NULL, p->planar_left, int16_t, samples);
    if (!l)
        return false;
    p->planar_left = l;

    int16_t *r = talloc_realloc(NULL, p->planar_right, int16_t, samples);
    if (!r)
        return false;
    p->planar_right = r;

    int16_t *m = talloc_realloc(NULL, p->planar_mono, int16_t, samples);
    if (!m)
        return false;
    p->planar_mono = m;

    p->planar_cap = samples;
    return true;
}

static void extract_planar_pcm(struct ao *ao, struct priv *p,
                               const uint8_t *interleaved, int samples)
{
    const int16_t *in = (const int16_t *)interleaved;
    int ch = ao->channels.num;

    if (p->mono_fast) {
        for (int i = 0; i < samples; i++) {
            int16_t s = read_s16le(&in[i]);
            write_s16le(&p->planar_left[i], s);
            write_s16le(&p->planar_right[i], s);
            write_s16le(&p->planar_mono[i], s);
        }
        return;
    }

    if (p->stereo_fast) {
        int fl = p->stereo_fl_idx;
        int fr = p->stereo_fr_idx;
        for (int i = 0; i < samples; i++) {
            const int16_t *frame = in + (size_t)i * 2;
            int16_t l = read_s16le(&frame[fl]);
            int16_t r = read_s16le(&frame[fr]);
            int16_t m = (int16_t)(((int32_t)l + (int32_t)r) >> 1);
            write_s16le(&p->planar_left[i], l);
            write_s16le(&p->planar_right[i], r);
            write_s16le(&p->planar_mono[i], m);
        }
        return;
    }

    for (int i = 0; i < samples; i++) {
        const int16_t *frame = in + (size_t)i * ch;
        float acc_l = 0.0f;
        float acc_r = 0.0f;
        for (int c = 0; c < ch; c++) {
            float sample = (float)read_s16le(&frame[c]);
            acc_l += sample * p->left_gain[c];
            acc_r += sample * p->right_gain[c];
        }
        int32_t l = (int32_t)lrintf(acc_l);
        int32_t r = (int32_t)lrintf(acc_r);
        l = MPCLAMP(l, INT16_MIN, INT16_MAX);
        r = MPCLAMP(r, INT16_MIN, INT16_MAX);
        int16_t m = (int16_t)((l + r) >> 1);
        write_s16le(&p->planar_left[i], (int16_t)l);
        write_s16le(&p->planar_right[i], (int16_t)r);
        write_s16le(&p->planar_mono[i], m);
    }
}

static void clear_ctrl_queue_locked(struct priv *p)
{
    while (p->ctrl_first) {
        struct cb_ctrl *cur = p->ctrl_first;
        p->ctrl_first = cur->next;
        talloc_free(cur);
    }
    p->ctrl_last = NULL;
}

static void enqueue_ctrl_locked(struct priv *p, int event)
{
    struct cb_ctrl *ev = talloc_ptrtype(NULL, ev);
    if (!ev)
        return;
    *ev = (struct cb_ctrl){
        .event = event,
        .sequence = p->next_sequence++,
        .reset_epoch = p->reset_epoch,
    };
    if (p->ctrl_last) {
        p->ctrl_last->next = ev;
    } else {
        p->ctrl_first = ev;
    }
    p->ctrl_last = ev;
    mp_cond_broadcast(&p->wakeup);
}

static void clear_queue_locked(struct priv *p)
{
    while (p->first) {
        struct cb_chunk *cur = p->first;
        p->first = cur->next;
        talloc_free(cur);
    }
    p->last = NULL;
    p->queued_samples = 0;
}

static void drop_oldest_locked(struct priv *p)
{
    struct cb_chunk *cur = p->first;
    if (!cur)
        return;

    p->first = cur->next;
    if (!p->first)
        p->last = NULL;
    p->queued_samples -= cur->samples;
    p->dropped_samples += cur->samples;
    talloc_free(cur);
}

static void enqueue_chunk_locked(struct priv *p, struct cb_chunk *chunk)
{
    chunk->sequence = p->next_sequence++;
    chunk->reset_epoch = p->reset_epoch;

    if (p->last) {
        p->last->next = chunk;
    } else {
        p->first = chunk;
    }
    p->last = chunk;
    p->queued_samples += chunk->samples;

    while (p->queued_samples > p->queue_limit_samples && p->first != p->last)
        drop_oldest_locked(p);

    mp_cond_broadcast(&p->wakeup);
}

static void drain_locked(struct ao *ao)
{
    struct priv *p = ao->priv;

    if (p->paused)
        return;

    double now = mp_time_sec();
    if (p->buffered > 0) {
        p->buffered -= (now - p->last_time) * ao->samplerate;
        if (p->buffered < 0)
            p->buffered = 0;
    }
    p->last_time = now;
}

static int init(struct ao *ao)
{
    struct priv *p = ao->priv;

    if (!mp_client_audio_output_cb_registered(ao->global->client_api)) {
        MP_ERR(ao, "No libmpv audio output callback registered.\n");
        return -1;
    }

    ao->format = AF_FORMAT_S16;

    struct mp_chmap_sel sel = {0};
    mp_chmap_sel_add_waveext(&sel);
    if (!ao_chmap_sel_adjust(ao, &sel, &ao->channels)) {
        MP_ERR(ao, "Unsupported channel layout.\n");
        return -1;
    }

    if (ao->channels.num <= 0 ||
        ao->channels.num > MPV_AUDIO_OUTPUT_CB_MAX_CHANNELS)
    {
        MP_ERR(ao, "Unsupported channel count.\n");
        return -1;
    }

    init_channel_mix_matrix(ao, p);

    p->last_time = mp_time_sec();
    p->queue_limit_samples = MPMAX(1, (int)(ao->samplerate * p->bufferlen + 0.5));
    ao->device_buffer = MPMAX(p->queue_limit_samples, p->outburst);

    mp_mutex_init(&p->lock);
    mp_cond_init(&p->wakeup);

    p->thread_valid = true;
    if (mp_thread_create(&p->thread, callback_thread, ao)) {
        p->thread_valid = false;
        mp_cond_destroy(&p->wakeup);
        mp_mutex_destroy(&p->lock);
        MP_ERR(ao, "Failed to create callback thread.\n");
        return -1;
    }

    return 0;
}

static void uninit(struct ao *ao)
{
    struct priv *p = ao->priv;

    if (p->thread_valid) {
        mp_mutex_lock(&p->lock);
        p->reset_epoch++;
        clear_queue_locked(p);
        enqueue_ctrl_locked(p, MPV_AUDIO_OUTPUT_CB_EVENT_UNINIT);
        p->terminate = true;
        mp_cond_broadcast(&p->wakeup);
        mp_mutex_unlock(&p->lock);

        mp_thread_join(p->thread);
        p->thread_valid = false;
    }

    mp_mutex_lock(&p->lock);
    clear_queue_locked(p);
    clear_ctrl_queue_locked(p);
    mp_mutex_unlock(&p->lock);

    talloc_free(p->planar_left);
    talloc_free(p->planar_right);
    talloc_free(p->planar_mono);
    p->planar_left = NULL;
    p->planar_right = NULL;
    p->planar_mono = NULL;
    p->planar_cap = 0;

    mp_cond_destroy(&p->wakeup);
    mp_mutex_destroy(&p->lock);
}

static void reset(struct ao *ao)
{
    struct priv *p = ao->priv;

    mp_mutex_lock(&p->lock);
    p->paused = false;
    p->buffered = 0;
    p->playing = false;
    p->reset_epoch++;
    clear_queue_locked(p);
    enqueue_ctrl_locked(p, MPV_AUDIO_OUTPUT_CB_EVENT_RESET);
    mp_mutex_unlock(&p->lock);
}

static bool set_pause(struct ao *ao, bool paused)
{
    struct priv *p = ao->priv;

    mp_mutex_lock(&p->lock);
    if (p->paused != paused) {
        drain_locked(ao);
        p->paused = paused;
        if (!p->paused)
            p->last_time = mp_time_sec();
        enqueue_ctrl_locked(p, paused ? MPV_AUDIO_OUTPUT_CB_EVENT_PAUSE
                                      : MPV_AUDIO_OUTPUT_CB_EVENT_RESUME);
    }
    mp_mutex_unlock(&p->lock);

    return true;
}

static void start(struct ao *ao)
{
    struct priv *p = ao->priv;

    mp_mutex_lock(&p->lock);
    drain_locked(ao);
    p->paused = false;
    p->last_time = mp_time_sec();
    p->playing = true;
    mp_cond_broadcast(&p->wakeup);
    mp_mutex_unlock(&p->lock);
}

static bool audio_write(struct ao *ao, void **data, int samples)
{
    struct priv *p = ao->priv;
    struct cb_chunk *first = NULL;
    struct cb_chunk *last = NULL;

    for (int pos = 0; pos < samples; ) {
        int chunk_samples = MPMIN(p->outburst, samples - pos);
        uint64_t bytes = (uint64_t)chunk_samples * ao->sstride;

        if (bytes > SIZE_MAX - sizeof(struct cb_chunk))
            goto error;

        struct cb_chunk *chunk =
            talloc_size(NULL, sizeof(*chunk) + (size_t)bytes);
        if (!chunk)
            goto error;

        *chunk = (struct cb_chunk){
            .samples = chunk_samples,
            .bytes = bytes,
        };
        memcpy(chunk->data, (uint8_t *)data[0] + pos * ao->sstride,
               (size_t)bytes);

#if BYTE_ORDER == BIG_ENDIAN
        uint16_t *s = (uint16_t *)chunk->data;
        for (int n = 0; n < chunk_samples * ao->channels.num; n++)
            s[n] = av_bswap16(s[n]);
#endif

        if (last) {
            last->next = chunk;
        } else {
            first = chunk;
        }
        last = chunk;
        pos += chunk_samples;
    }

    mp_mutex_lock(&p->lock);
    drain_locked(ao);
    p->buffered += samples;
    while (first) {
        struct cb_chunk *cur = first;
        first = cur->next;
        cur->next = NULL;
        enqueue_chunk_locked(p, cur);
    }
    mp_mutex_unlock(&p->lock);

    return true;

error:
    while (first) {
        struct cb_chunk *cur = first;
        first = cur->next;
        talloc_free(cur);
    }
    return false;
}

static void get_state(struct ao *ao, struct mp_pcm_state *state)
{
    struct priv *p = ao->priv;

    mp_mutex_lock(&p->lock);
    drain_locked(ao);

    int buffered = MPCLAMP((int)p->buffered, 0, ao->device_buffer);
    int free_samples = ao->device_buffer - buffered;
    free_samples = free_samples / p->outburst * p->outburst;

    double delay = p->buffered / ao->samplerate;
    double ext_delay = mp_client_audio_output_cb_get_external_delay(
        ao->global->client_api, mp_time_sec());
    if (ext_delay >= 0.0)
        delay += ext_delay;

    *state = (struct mp_pcm_state){
        .free_samples = free_samples,
        .queued_samples = buffered,
        .delay = delay,
        .playing = p->playing && p->buffered > 0,
    };

    mp_mutex_unlock(&p->lock);
}

static void fill_ex_layout(struct ao *ao, mpv_audio_output_cb_ex_info *ex)
{
    ex->struct_size = sizeof(*ex);
    ex->format = MPV_AUDIO_OUTPUT_CB_FORMAT_S16LE;
    ex->sample_rate = ao->samplerate;
    ex->channels = ao->channels.num;
    ex->channel_mask = mp_chmap_to_waveext(&ao->channels);
    for (int n = 0; n < ao->channels.num; n++)
        ex->channel_layout[n] = ao->channels.speaker[n];
}

static MP_THREAD_VOID callback_thread(void *arg)
{
    struct ao *ao = arg;
    struct priv *p = ao->priv;

    mp_thread_set_name("ao/callback");

    while (1) {
        mp_mutex_lock(&p->lock);
        while (!p->terminate && !p->ctrl_first && (p->paused || !p->first))
            mp_cond_wait(&p->wakeup, &p->lock);

        if (p->ctrl_first) {
            struct cb_ctrl *ev = p->ctrl_first;
            p->ctrl_first = ev->next;
            if (!p->ctrl_first)
                p->ctrl_last = NULL;
            uint64_t dropped_samples = p->dropped_samples;
            mp_mutex_unlock(&p->lock);

            if (mp_client_audio_output_cb_ex_registered(ao->global->client_api)) {
                mpv_audio_output_cb_ex_info ex = {
                    .event = ev->event,
                    .sequence = ev->sequence,
                    .reset_epoch = ev->reset_epoch,
                    .dropped_samples = dropped_samples,
                };
                fill_ex_layout(ao, &ex);
                mp_client_audio_output_cb_ex_call(ao->global->client_api, NULL, &ex);
            }
            talloc_free(ev);
            continue;
        }

        if (p->terminate) {
            mp_mutex_unlock(&p->lock);
            break;
        }

        struct cb_chunk *chunk = p->first;
        p->first = chunk->next;
        if (!p->first)
            p->last = NULL;
        p->queued_samples -= chunk->samples;
        uint64_t dropped_samples = p->dropped_samples;
        mp_mutex_unlock(&p->lock);

        if (mp_client_audio_output_cb_ex_registered(ao->global->client_api)) {
            mpv_audio_output_cb_ex_info ex = {
                .event = MPV_AUDIO_OUTPUT_CB_EVENT_DATA,
                .samples = chunk->samples,
                .bytes = chunk->bytes,
                .sequence = chunk->sequence,
                .reset_epoch = chunk->reset_epoch,
                .dropped_samples = dropped_samples,
            };
            fill_ex_layout(ao, &ex);
            if (chunk->samples > 0 && ensure_planar_buffers(p, chunk->samples)) {
                extract_planar_pcm(ao, p, chunk->data, chunk->samples);
                ex.planar_mask = MPV_AUDIO_OUTPUT_CB_PLANAR_LEFT |
                                 MPV_AUDIO_OUTPUT_CB_PLANAR_RIGHT |
                                 MPV_AUDIO_OUTPUT_CB_PLANAR_MONO;
                ex.planar_bytes = (uint64_t)chunk->samples * sizeof(int16_t);
                ex.left_pcm = p->planar_left;
                ex.right_pcm = p->planar_right;
                ex.mono_pcm = p->planar_mono;
            }
            mp_client_audio_output_cb_ex_call(ao->global->client_api, chunk->data, &ex);
        }

        mpv_audio_output_cb_info info = {
            .format = MPV_AUDIO_OUTPUT_CB_FORMAT_S16LE,
            .sample_rate = ao->samplerate,
            .channels = ao->channels.num,
            .samples = chunk->samples,
            .bytes = chunk->bytes,
            .sequence = chunk->sequence,
            .dropped_samples = dropped_samples,
            .channel_mask = mp_chmap_to_waveext(&ao->channels),
        };
        for (int n = 0; n < ao->channels.num; n++)
            info.channel_layout[n] = ao->channels.speaker[n];
        mp_client_audio_output_cb_call(ao->global->client_api, chunk->data, &info);
        talloc_free(chunk);
    }

    MP_THREAD_RETURN();
}

#define OPT_BASE_STRUCT struct priv

const struct ao_driver audio_out_callback = {
    .description = "libmpv audio output callback",
    .name      = "callback",
    .init      = init,
    .uninit    = uninit,
    .reset     = reset,
    .get_state = get_state,
    .set_pause = set_pause,
    .write     = audio_write,
    .start     = start,
    .priv_size = sizeof(struct priv),
    .priv_defaults = &(const struct priv) {
        .bufferlen = 0.02,
        .outburst = 256,
    },
    .options = (const struct m_option[]) {
        {"buffer", OPT_FLOAT(bufferlen), M_RANGE(0, 100)},
        {"outburst", OPT_INT(outburst), M_RANGE(1, 100000)},
        {0}
    },
    .options_prefix = "ao-callback",
};
