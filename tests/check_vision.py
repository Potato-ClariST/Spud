"""Run against a local Spud vision server with MTP-2. Requires Pillow."""
import argparse
import base64
import io
import json
import time
from urllib.error import HTTPError
from urllib.request import Request, urlopen
from PIL import Image, ImageDraw, ImageFont


def image(color, fmt='PNG', size=(160, 96)):
    buf = io.BytesIO()
    pixels = Image.new('RGB', size, color)
    if color == 'navy':
        draw = ImageDraw.Draw(pixels)
        draw.text((16, 12), 'STATUS', font=ImageFont.truetype('arial.ttf', 22), fill='white')
        draw.text((16, 42), 'OPEN 42', font=ImageFont.truetype('arialbd.ttf', 54), fill='white')
    pixels.save(buf, fmt)
    value = base64.b64encode(buf.getvalue()).decode()
    return part(f'data:image/{fmt.lower()};base64,{value}')


def part(url):
    return dict(type='image_url', image_url=dict(url=url))


def text(s):
    return dict(type='text', text=s)


def user(*parts):
    return dict(role='user', content=list(parts))


def main(base, expected=None, text_mode="mtp-2"):
    info = json.load(urlopen(base + '/v1/models', timeout=10))['data'][0]
    assert info['vision']

    def send(messages, stream=False, bad=False, cancel=False, max_tokens=48, cached_image=False):
        body = dict(model=info['id'], messages=messages, temperature=0, max_tokens=max_tokens,
                    reasoning_effort='off', stream=stream)
        if stream:
            body['stream_options'] = dict(include_usage=True, include_timings=True)
        req = Request(base + '/v1/chat/completions', json.dumps(body).encode(),
                      {'Content-Type': 'application/json'})
        try:
            reply = urlopen(req, timeout=90)
        except HTTPError as e:
            if bad and e.code == 400:
                reason = json.load(e)['error']['message']
                assert reason
                return reason
            raise
        assert not bad
        with reply:
            if not stream:
                data = json.load(reply)
                answer = data['choices'][0]['message']['content']
            else:
                answer = ''
                for line in reply:
                    if not line.startswith(b'data: '):
                        continue
                    if cancel:
                        return
                    if line.strip() == b'data: [DONE]':
                        break
                    data = json.loads(line[6:])
                    for choice in data['choices']:
                        answer += choice['delta'].get('content', '')
                else:
                    raise AssertionError('truncated stream')
                mode = data['timings']['speculation']
                visual = 'image_url' in json.dumps(messages)
                assert mode == ('off' if visual and text_mode == 'ngram' else text_mode), mode
                report = data['timings'].get('vision')
                if not visual:
                    assert report is None
                elif cached_image:
                    assert report['device'] == 'cached' and report['encode_s'] == 0
                else:
                    assert report['encode_s'] > 0
                    assert (report['workspace_bytes'] > 0) == (report['device'] == 'gpu')
                    if expected:
                        assert report['device'] == ('cpu' if expected == 'fallback' else expected), report
                        assert report['fallback'] == (expected == 'fallback'), report
        cached = data['usage']['prompt_tokens_details']['cached_tokens']
        print(repr(answer), 'cached', cached, flush=True)
        return answer.strip().lower(), cached

    question = text('What is the dominant color of the image? One word only.')
    red = image('red')
    blue = image('blue', 'JPEG')
    if expected == 'reject':
        reason = send([user(red, question)], stream=True, bad=True)
        assert 'scratch bytes' in reason, reason
        assert '4' in send([user(text('What is 2 + 2? Reply with one digit.'))], True)[0]
        print('Forced GPU rejected insufficient space before streaming')
        return
    for url in ['https://example.invalid/image.png', 'file:///abc', 'data:image/png;base64,!!!',
                'data:image/png;base64,YWJj', 'data:image/gif;base64,YWJj']:
        send([user(part(url), question)], bad=True)
    for count in (4, 5, 64, 65):
        send([user(*([red] * count), question)], max_tokens=1)
    # Reject excessive bodies at the HTTP layer before tokenization.
    limit = json.load(urlopen(base + '/v1/models', timeout=10))['max_request_bytes']
    # The server rejects Content-Length immediately. Avoid racing a connection
    # close while uploading a real 64+ MiB test body.
    oversized = Request(base + '/v1/chat/completions', b'',
                        {'Content-Type': 'application/json', 'Content-Length': str(limit + 1)})
    try:
        urlopen(oversized, timeout=10).close()
    except HTTPError as e:
        assert e.code == 413 and json.load(e)['error']['message']
    else:
        raise AssertionError('accepted an oversized request')
    send([user(image('red', size=(8193, 32)))], bad=True)
    send([dict(role='assistant', content=[red])], bad=True)
    send([user(red)], bad=True, max_tokens=info['context_length'])
    first = user(red, question)
    assert 'red' in send([first])[0]
    a, hit = send([first], True, cached_image=True)
    assert 'red' in a and hit > 0
    second = user(blue, question)
    a, hit = send([second], True)
    assert 'blue' in a and not hit
    follow = [second, dict(role='assistant', content=' blue'),
              user(text('Repeat the color in one word.'))]
    a, hit = send(follow, True, cached_image=True)
    assert 'blue' in a and hit > 0
    screen = image('navy', size=(320, 128))
    a, _ = send([user(text('Read all text shown in this image. Output only the text.'), screen)])
    assert 'status' in a and 'open 42' in a
    a, _ = send([user(red, text('First image.'), blue, text('List the two colors in order.'))], True)
    assert 0 <= a.find('red') < a.find('blue')
    # Resize to the token budget and cross the sparse attention boundary.
    green = user(text(' notes' * 2100), image('green', size=(768, 512)), question)
    send([green], True, cancel=True)
    time.sleep(.25)
    a, hit = send([green], True)
    assert 'green' in a and hit == 0
    a, hit = send([user(text('What is 2 + 2? Reply with one digit.'))], True)
    assert '4' in a and hit == 0
    print('Vision HTTP checks passed')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--base', default='http://127.0.0.1:8081')
    parser.add_argument('--expect', choices=('cpu', 'gpu', 'fallback', 'reject'))
    parser.add_argument('--text-mode', choices=('off', 'ngram', 'mtp-1', 'mtp-2', 'mtp-2+ngram'), default='mtp-2')
    args = parser.parse_args()
    main(args.base, args.expect, args.text_mode)
